"""
Layer 3 (`suika_vnext.rl.ppo_loss`): Exact 3-Branch Analytical Forward KL (`AlphaStar`),
SAC Dual Adaptive Entropy (`Haarnoja Eq. 18`), Segmented Round-Boundary GAE, and Decoupled
`HLGaussCritic` + Clipped Surrogate Recurrent PPO Updater for `SuikaPolicyVNext`.

训练约束见 `docs/PPO_TRAINING_ARCHITECTURE.md`，多教师配置见 `docs/TRAINING_SYSTEM_PLAYBOOK.md`。
  1. Actor PPO Surrogate, Analytical Forward KL `D_KL(pi_teacher || pi_theta)`, and Action-Tree Entropy
     are evaluated EXCLUSIVELY on Semi-MDP decision frames (`decision_made == True`), passing the
     exact recorded `charge_lock_btn` so `Epoch-0, Step-0` importance ratio equals `1.000000`.
  2. `HLGaussCritic` (`[-5.0, +5.0]`, 81 bins) updates on 100% of active battle frames using detached
     spatial+temporal features first, then refreshes `V_new(s_t)` and fresh GAE advantages before
     Actor epochs (Andrychowicz et al., ICLR 2021 Sec. 3.5).
  3. Supports explicit Critic Warm-Start (`critic_warmup_updates`, RPG ICLR 2021 Sec. 3) where only
     `HLGaussCritic` updates while the pretrained `S4 BC` Actor stays 100% untouched.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from ..config import INVALID_INTENT, N_BTN, N_DIR, N_HOLD, N_INTENT, SKILL_INTENTS
from ..model import LiveStateVNext, SuikaPolicyVNext


class DualAdaptiveEntropy:
    """
    Lagrangian dual entropy temperature controller (Haarnoja et al., SAC Sec. 5 Eq. 18):
      `log_alpha <- log_alpha - lr_alpha * (H_empirical - H_target)`
    Prevents late-stage self-play entropy collapse (`73% WAIT` turtle degeneration) automatically.
    """

    def __init__(
        self,
        *,
        init_alpha: float = 0.005,
        target_entropy: Optional[float] = None,
        target_ratio_of_initial: float = 0.78,
        lr_alpha: float = 0.25,
        alpha_min: float = 0.0005,
        alpha_max: float = 0.035,
    ) -> None:
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        clamped = min(max(float(init_alpha), self.alpha_min), self.alpha_max)
        self.log_alpha = math.log(clamped)
        self.target_entropy = None if target_entropy is None else float(target_entropy)
        self.target_ratio_of_initial = float(target_ratio_of_initial)
        self.lr_alpha = float(lr_alpha)

    @property
    def alpha(self) -> float:
        return min(max(math.exp(self.log_alpha), self.alpha_min), self.alpha_max)

    def maybe_calibrate_target(self, anchor_mean_entropy: float) -> float:
        if self.target_entropy is None:
            self.target_entropy = max(0.20, float(anchor_mean_entropy) * self.target_ratio_of_initial)
        return self.target_entropy

    @property
    def alpha_bound(self) -> str:
        if self.log_alpha <= math.log(self.alpha_min):
            return "min"
        if self.log_alpha >= math.log(self.alpha_max):
            return "max"
        return "ok"

    def update(self, current_entropy: float) -> float:
        if self.target_entropy is None:
            self.maybe_calibrate_target(current_entropy)
        assert self.target_entropy is not None
        # When current_entropy < target_entropy, (cur - target) < 0 -> log_alpha INCREASES!
        self.log_alpha -= self.lr_alpha * (float(current_entropy) - self.target_entropy)
        lo, hi = math.log(self.alpha_min), math.log(self.alpha_max)
        self.log_alpha = min(max(self.log_alpha, lo), hi)
        return self.alpha

    def state_dict(self) -> Dict[str, Any]:
        return {
            "log_alpha": self.log_alpha,
            "target_entropy": self.target_entropy,
            "target_ratio_of_initial": self.target_ratio_of_initial,
            "lr_alpha": self.lr_alpha,
            "alpha_min": self.alpha_min,
            "alpha_max": self.alpha_max,
        }

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        self.log_alpha = float(d.get("log_alpha", self.log_alpha))
        te = d.get("target_entropy", self.target_entropy)
        self.target_entropy = None if te is None else float(te)
        for key in ("target_ratio_of_initial", "lr_alpha", "alpha_min", "alpha_max"):
            if key in d:
                setattr(self, key, float(d[key]))


def _categorical_forward_kl(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """Exact `D_KL(Categorical(logits_p) || Categorical(logits_q))` in FP32 (`>= 0`)."""
    log_p = F.log_softmax(logits_p.float(), dim=-1)
    log_q = F.log_softmax(logits_q.float(), dim=-1).clamp_min(-30.0)
    p = log_p.exp()
    term = p * (log_p - log_q)
    return term.masked_fill(p <= 0.0, 0.0).sum(dim=-1).clamp_min(0.0)


def _bernoulli_forward_kl(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """Exact elementwise `D_KL(Bernoulli(logits_p) || Bernoulli(logits_q))` in FP32 (`>= 0`)."""
    lp1 = F.logsigmoid(logits_p.float())
    lp0 = F.logsigmoid(-logits_p.float())
    lq1 = F.logsigmoid(logits_q.float()).clamp_min(-30.0)
    lq0 = F.logsigmoid(-logits_q.float()).clamp_min(-30.0)
    p1 = lp1.exp()
    p0 = lp0.exp()
    kl = p1 * (lp1 - lq1) + p0 * (lp0 - lq0)
    return kl.clamp_min(0.0)


def compute_tree_forward_kl(
    net: SuikaPolicyVNext,
    anchor_net: SuikaPolicyVNext,
    feat_cur: torch.Tensor,
    feat_anc: torch.Tensor,
    intent: torch.Tensor,
    direction: torch.Tensor,
    buttons: torch.Tensor,
    trig: torch.Tensor,
    *,
    charge_lock_btn: Optional[torch.Tensor] = None,
    charge_continue_threshold: float = 0.55,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Exact Analytical Mode-Covering Forward KL `D_KL(pi_BC(. | s) || pi_theta(. | s))`
    (AlphaStar `rl.py` L85-90) over `SuikaPolicyVNext`'s 3-branch Universal-Hold action tree:
      1. Root `intent` (9-way exact categorical Forward KL, `INVALID_INTENT=5` masked);
      2. Branch 1 (`intent == 0`), weighted by `P_BC(intent == 0 | s)`:
           - 9-way `dir` categorical Forward KL +
           - Exact expectation over ALL 9 directions `d ~ P_BC(d | s)` of the 6-button Bernoulli Forward KL
             (ensures off-sample buttons like `spell_card` & `change_card` NEVER lose their BC gradient!);
      3. Branch 2 (`intent in {1,2,3,4,8}`), weighted by `P_BC(intent = k | s)` across ALL 5 skill motions:
           - Exact 2-way `trig` (B vs C) categorical Forward KL for every skill motion simultaneously!
      4. Universal Final Beat `hold` (4-way `1..4f` categorical Forward KL on the realized canonical prefix).
    """
    N = feat_cur.shape[0]
    if N == 0:
        z = feat_cur.sum() * 0.0
        return z, {"kl_intent": z, "kl_dir": z, "kl_btn": z, "kl_trig": z, "kl_hold": z}

    dev = feat_cur.device
    iy = intent.clamp(0, N_INTENT - 1).long()
    dy = direction.clamp(0, N_DIR - 1).long()
    by = buttons.float()
    ty = trig.clamp(0, 1).long()

    # --- Learner logits ---
    il_q = net.intent_logits(feat_cur).float()
    il_q[..., INVALID_INTENT] = -1e9
    dl_q = net.dir_logits(feat_cur).float()
    il_q_eff, lock_q, cb_q = net._compute_charge_hysteresis_state(
        feat_cur, il_q, dl_q, 1.0, charge_lock_btn, charge_continue_threshold
    )

    # --- Frozen BC Anchor logits ---
    with torch.no_grad():
        il_p = anchor_net.intent_logits(feat_anc).float()
        il_p[..., INVALID_INTENT] = -1e9
        dl_p = anchor_net.dir_logits(feat_anc).float()
        il_p_eff, lock_p, cb_p = anchor_net._compute_charge_hysteresis_state(
            feat_anc, il_p, dl_p, 1.0, charge_lock_btn, charge_continue_threshold
        )
        p_intent = F.softmax(il_p_eff, dim=-1)  # [N, 9]
        p_dir = F.softmax(dl_p, dim=-1)        # [N, 9]

    # 1. Root Intent Forward KL
    kl_intent = _categorical_forward_kl(il_p_eff, il_q_eff)  # [N]

    # 2. Branch 1 (`intent == 0`): Direction + Exact 9-Direction Marginalized 6-Button Forward KL
    p_i0 = p_intent[:, 0]  # [N]
    kl_dir_raw = _categorical_forward_kl(dl_p, dl_q)  # [N]

    all_dirs = torch.arange(N_DIR, device=dev, dtype=torch.long).unsqueeze(0).expand(N, N_DIR).reshape(-1)
    feat_q_rep = feat_cur.unsqueeze(1).expand(N, N_DIR, -1).reshape(N * N_DIR, -1)
    bl_q_all = net.btn_logits(feat_q_rep, all_dirs).float().view(N, N_DIR, N_BTN)
    if lock_q is not None and cb_q is not None:
        lock_q_rep = lock_q.unsqueeze(1).expand(N, N_DIR)
        cb_q_rep = cb_q.unsqueeze(1).expand(N, N_DIR)
        bl_q_all = net._apply_btn_charge_lock(bl_q_all, lock_q_rep, cb_q_rep)

    with torch.no_grad():
        feat_p_rep = feat_anc.unsqueeze(1).expand(N, N_DIR, -1).reshape(N * N_DIR, -1)
        bl_p_all = anchor_net.btn_logits(feat_p_rep, all_dirs).float().view(N, N_DIR, N_BTN)
        if lock_p is not None and cb_p is not None:
            lock_p_rep = lock_p.unsqueeze(1).expand(N, N_DIR)
            cb_p_rep = cb_p.unsqueeze(1).expand(N, N_DIR)
            bl_p_all = anchor_net._apply_btn_charge_lock(bl_p_all, lock_p_rep, cb_p_rep)

    kl_btn_per_dir = _bernoulli_forward_kl(bl_p_all, bl_q_all).sum(dim=-1)  # [N, 9]
    kl_btn_raw = (p_dir * kl_btn_per_dir).sum(dim=-1)                       # [N]

    kl_dir = p_i0 * kl_dir_raw
    kl_btn = p_i0 * kl_btn_raw

    # 3. Branch 2 (`intent in {1,2,3,4,8}`): Exact 5-Skill Marginalized Trigger Forward KL
    n_sk = len(SKILL_INTENTS)
    sk_ids = torch.tensor(SKILL_INTENTS, device=dev, dtype=torch.long)
    sk_grid = sk_ids.unsqueeze(0).expand(N, n_sk).reshape(-1)
    feat_q_sk = feat_cur.unsqueeze(1).expand(N, n_sk, -1).reshape(N * n_sk, -1)
    tl_q_all = net.trig_logits(feat_q_sk, sk_grid).float().view(N, n_sk, 2)
    with torch.no_grad():
        feat_p_sk = feat_anc.unsqueeze(1).expand(N, n_sk, -1).reshape(N * n_sk, -1)
        tl_p_all = anchor_net.trig_logits(feat_p_sk, sk_grid).float().view(N, n_sk, 2)
        p_sk = p_intent.index_select(1, sk_ids)  # [N, 5]
    kl_trig = (p_sk * _categorical_forward_kl(tl_p_all, tl_q_all)).sum(dim=-1)  # [N]

    # 4. Universal Hold Forward KL on the realized canonical final-beat prefix
    eff_dir_q, eff_btn_q = net.canonical_final_beat(iy, dy, by, ty, dtype=feat_cur.dtype)
    hl_q = net.hold_logits(feat_cur, iy, eff_dir_q, eff_btn_q).float()
    with torch.no_grad():
        eff_dir_p, eff_btn_p = anchor_net.canonical_final_beat(iy, dy, by, ty, dtype=feat_anc.dtype)
        hl_p = anchor_net.hold_logits(feat_anc, iy, eff_dir_p, eff_btn_p).float()
    kl_hold = _categorical_forward_kl(hl_p, hl_q)  # [N]

    kl_total = kl_intent + kl_dir + kl_btn + kl_trig + kl_hold
    parts = {
        "kl_intent": kl_intent.detach(),
        "kl_dir": kl_dir.detach(),
        "kl_btn": kl_btn.detach(),
        "kl_trig": kl_trig.detach(),
        "kl_hold": kl_hold.detach(),
    }
    return kl_total, parts


def compute_segmented_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    round_done: torch.Tensor,
    bootstrap: torch.Tensor,
    *,
    gamma: float = 0.999,
    gae_lambda: float = 0.97,
    v_min: float = -4.95,
    v_max: float = 4.95,
    truncated: Optional[torch.Tensor] = None,
    trunc_values: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    真实终局同时切断自举和递推。外部截断只切断递推，并使用重开前的末态价值。
    Clamps value targets safely within `HLGaussCritic([-5.0, +5.0])` support.
    """
    S, T = rewards.shape
    rew = rewards.float()
    val = values.float()
    done = round_done.bool()
    if (truncated is None) != (trunc_values is None):
        raise ValueError("truncated and trunc_values must be supplied together")
    if truncated is not None:
        if truncated.shape != val.shape or trunc_values.shape != val.shape:
            raise ValueError("TimeLimit tensors must have shape [S,T]")
        done = done | truncated.bool()
        rew = rew + float(gamma) * torch.where(truncated.bool(), trunc_values.float(), 0.0)
    future = bootstrap.float().view(S)
    trace = torch.zeros_like(future)
    adv = torch.empty_like(val)

    for t in range(T - 1, -1, -1):
        alive = (~done[:, t]).float()
        delta = rew[:, t] + float(gamma) * alive * future - val[:, t]
        trace = delta + float(gamma * gae_lambda) * alive * trace
        adv[:, t] = trace
        future = val[:, t]

    returns = (adv + val).clamp(float(v_min), float(v_max))
    return adv, returns


@dataclass
class ChunkedRolloutBatch:
    """
    GPU-ready `[N_chunks, C, ...]` chunked recurrent rollout batch with exact chunk-start `LiveStateVNext`
    for both the learner (`init_state`) and the frozen BC KL anchor (`anchor_init_state`).
    """

    num_streams: int
    steps_per_stream: int
    chunk_len: int
    x_chunks: Dict[str, torch.Tensor]           # each `[N_chunks, C, ...]`
    init_state: LiveStateVNext                  # batched `[N_chunks, ...]`
    anchor_init_state: Optional[LiveStateVNext] # 无 KL 时不分配
    reset_mask: torch.Tensor                    # `[N_chunks, C]` bool (full match reset)
    round_reset_mask: torch.Tensor              # `[N_chunks, C]` bool (intra-match round reset)
    round_done: torch.Tensor                    # `[N_chunks, C]` bool (GAE round cut)
    active_decision: torch.Tensor               # `[N_chunks, C]` bool (`decision_made == True`)
    defense_threat: torch.Tensor                # `[N_chunks, C]` bool (`kl_threat_scale` gate)
    rewards: torch.Tensor                       # `[N_chunks, C]` float32
    bootstrap: torch.Tensor                     # `[N_chunks]` float32 (`V(s_T)` on tail chunks, filled during fresh GAE)
    intent: torch.Tensor                        # `[N_chunks, C]` int64
    direction: torch.Tensor                     # `[N_chunks, C]` int64
    buttons: torch.Tensor                       # `[N_chunks, C, 6]` float32
    trig: torch.Tensor                          # `[N_chunks, C]` int64
    hold: torch.Tensor                          # `[N_chunks, C]` int64
    charge_lock_btn: torch.Tensor               # `[N_chunks, C]` int64 (`-1` when unlocked)
    old_log_prob: torch.Tensor                  # `[N_chunks, C]` float32 (valid on `active_decision`)
    tail_bootstrap: torch.Tensor                # `[S]` float32 terminal `V(s_T)` for each stream `0..S-1`
    active_frame: Optional[torch.Tensor] = None # `[N_chunks, C]` bool (active battle frames for Critic; None = all True)
    anchor_core: Optional[torch.Tensor] = None  # optional precomputed `[N_chunks, C, d_model]` from `_assemble_gpu_chunk_batch`
    tail_valid_mask: Optional[torch.Tensor] = None            # `[S]` bool (streams needing non-zero tail bootstrap)
    tail_st_det: Optional[Dict[str, torch.Tensor]] = None     # detached `[S, ...]` spatial features at `s_T` for fresh `V_new(s_T)`
    tail_core_det: Optional[torch.Tensor] = None              # detached `[S, d_model]` temporal core at `s_T` for fresh `V_new(s_T)`
    # 只为实际截断的帧保存末态特征，避免按全轨迹复制 KV 缓存。
    trunc_indices: Optional[torch.Tensor] = None
    trunc_st: Optional[Dict[str, torch.Tensor]] = None
    trunc_core: Optional[torch.Tensor] = None
    secondary_anchor_core: Optional[torch.Tensor] = None
    entropy_ref_core: Optional[torch.Tensor] = None


def gradient_probe(ppo, regularizer, params):
    """读同一小批的两组 Actor 梯度，不写 .grad，不包含熵奖励或裁剪。"""
    params = tuple(p for p in params if p.requires_grad)
    def vector(loss):
        if loss is None or not loss.requires_grad:
            return None
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        return torch.cat([(g if g is not None else torch.zeros_like(p)).detach().reshape(-1)
                          for p, g in zip(params, grads)]).float()

    a, b = vector(ppo), vector(regularizer)
    zero = ppo.new_zeros((), dtype=torch.float32)
    na = zero if a is None else torch.linalg.vector_norm(a)
    nb = zero if b is None else torch.linalg.vector_norm(b)
    cosine = zero if a is None or b is None else (a @ b) / (na * nb).clamp_min(1e-30)
    values = torch.stack((na, nb, cosine.clamp(-1., 1.))).tolist()
    return {key: v if math.isfinite(v) else None for key, v in
            zip(("ppo_grad_norm", "kl_grad_norm", "ppo_kl_grad_cos"), values)}


def _probe_chunk(actor_terms, indexes, active):
    chosen = active.any(dim=1).nonzero(as_tuple=True)[0][:1]
    return actor_terms(indexes.index_select(0, chosen), active.index_select(0, chosen), measuring=True)


def weighted_kl(primary, secondary, primary_coef, secondary_coef, threat, threat_scale):
    """先分别按威胁帧权重取均值，再加权求和，保持原主教师日志的口径。"""
    def mean(term):
        if threat_scale != 1.0:
            term = term * torch.where(threat, term.new_tensor(float(threat_scale)), term.new_tensor(1.0))
        return term.mean()
    if not secondary_coef:
        return primary_coef * mean(primary) if primary_coef else primary.new_zeros(())
    return primary_coef * mean(primary) + secondary_coef * mean(secondary)


def ppo_update_chunks(
    net: SuikaPolicyVNext,
    anchor_net: Optional[SuikaPolicyVNext],
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    batch: ChunkedRolloutBatch,
    entropy_ctrl: DualAdaptiveEntropy,
    *,
    clip_eps: float = 0.20,
    kl_coef: float = 0.06,
    secondary_kl_net: Optional[SuikaPolicyVNext] = None,
    secondary_kl_coef: float = 0.0,
    entropy_ref_net: Optional[SuikaPolicyVNext] = None,
    kl_threat_scale: float = 1.0,
    gamma: float = 0.999,
    gae_lambda: float = 0.97,
    critic_epochs: int = 4,
    actor_epochs: int = 2,
    minibatch_chunks: int = 32,
    grad_clip: float = 0.5,
    target_kl: float = 0.025,
    is_critic_warmup: bool = False,
    charge_continue_threshold: float = 0.55,
    assert_step0_ratio_tol: float = 2e-3,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    Execute one full Clean-RL Decoupled PPO Update:
      1. Forward pass in FP32 to verify `Epoch-0, Step-0` ratio `== 1.000` (`|new_lp - old_lp| < tol`),
         compute frozen BC Anchor `feat_anc`, and cache detached spatial+temporal features for `HLGaussCritic`.
      2. Train `HLGaussCritic` (`net.critic.loss`) for `critic_epochs`, then recompute fresh `V_new(s_t)`
         and fresh `[S, T_roll]` GAE advantages (Andrychowicz et al., ICLR 2021 Sec. 3.5).
      3. If `not is_critic_warmup`: run `actor_epochs` of minibatch recurrent PPO + exact analytical Forward KL
         (`kl_threat_scale` on `defense_threat` frames) + SAC Dual Adaptive Entropy, with Schulman `k3` KL guard.
    """
    dev = next(net.parameters()).device
    net.eval()  # deterministic `extra_dropout_p=0.0` parity with live `LiveAgentSession`!
    if kl_coef and anchor_net is None:
        raise ValueError("启用主 KL 必须提供教师")
    if secondary_kl_coef and (secondary_kl_net is None or batch.secondary_anchor_core is None):
        raise ValueError("启用第二 KL 必须提供独立的教师状态")
    if kl_coef:
        anchor_net.eval()
    probe = dict(ppo_grad_norm=None, kl_grad_norm=None, ppo_kl_grad_cos=None)
    head_ent = {f"ent_{k}": 0. for k in ("intent", "dir", "btn", "trig", "hold")}

    N_c = batch.reset_mask.shape[0]
    C = batch.chunk_len
    S = batch.num_streams
    T_s = batch.steps_per_stream
    chunks_per_stream = T_s // C
    assert N_c == S * chunks_per_stream, f"Expected N_c={S}*{chunks_per_stream}, got {N_c}"

    # ------------------------------------------------------------------
    # Phase 1: Exact FP32 Pre-Update Parity Check, Anchor Features, & Critic Feature Cache
    # ------------------------------------------------------------------
    with torch.no_grad():
        core_0, _, _, st_0 = net.forward_sequence(
            batch.x_chunks,
            extra_dropout_p=0.0,
            reset_mask=batch.reset_mask,
            round_reset_mask=batch.round_reset_mask,
            state_init=batch.init_state,
            return_state=False,
        )
        # 兼容直接调用旧接口的训练器，首次校准可复用它提供的锚点特征。
        legacy_ref = entropy_ctrl.target_entropy is None and entropy_ref_net is None
        anc_core_all = batch.anchor_core if kl_coef or legacy_ref else None
        if legacy_ref and batch.entropy_ref_core is not None and not kl_coef:
            anc_core_all = batch.entropy_ref_core
        if (kl_coef or legacy_ref) and anc_core_all is None and anchor_net is not None:
            anc_core_all, _, _, _ = anchor_net.forward_sequence(
                batch.x_chunks,
                extra_dropout_p=0.0,
                reset_mask=batch.reset_mask,
                round_reset_mask=batch.round_reset_mask,
                state_init=batch.anchor_init_state,
                return_state=False,
            )
        v_before = net.value(st_0, h_temp=core_0)  # [N_c, C]

        act_m = batch.active_decision
        n_decisions = int(act_m.sum().item())
        if n_decisions > 0:
            parts = {}
            lp_0, ent_0 = net.evaluate_actions(
                core_0[act_m],
                batch.intent[act_m],
                batch.direction[act_m],
                batch.buttons[act_m],
                batch.trig[act_m],
                batch.hold[act_m],
                charge_lock_btn=batch.charge_lock_btn[act_m],
                charge_continue_threshold=charge_continue_threshold,
                entropy_parts=parts,
            )
            head_ent.update(zip(parts, torch.stack(list(parts.values())).tolist()))
            init_lp_diff = float((lp_0 - batch.old_log_prob[act_m]).abs().max().item())
            if assert_step0_ratio_tol > 0.0 and init_lp_diff > float(assert_step0_ratio_tol):
                raise AssertionError(
                    f"PPO Step-0 log_prob isomorphism violated! max |lp_0 - old_lp| = {init_lp_diff:.6f} > {assert_step0_ratio_tol}"
                )
            if entropy_ctrl.target_entropy is None:
                ref = entropy_ref_net if entropy_ref_net is not None else anchor_net
                ref_core = batch.entropy_ref_core if entropy_ref_net is not None else anc_core_all
                if ref is None or ref_core is None:
                    raise ValueError("首次熵校准缺少参考模型或时序特征")
                _, anc_ent_0 = ref.evaluate_actions(
                    ref_core[act_m], batch.intent[act_m], batch.direction[act_m],
                    batch.buttons[act_m], batch.trig[act_m], batch.hold[act_m],
                    charge_lock_btn=batch.charge_lock_btn[act_m],
                    charge_continue_threshold=charge_continue_threshold,
                )
                entropy_ctrl.maybe_calibrate_target(float(anc_ent_0.mean().item()))
            init_entropy = float(ent_0.mean().item())
        else:
            init_lp_diff = 0.0
            init_entropy = 0.0

        # Compute pre-update GAE targets to train Critic
        v_stream_0 = v_before.view(S, T_s)
        rew_stream = batch.rewards.view(S, T_s)
        done_stream = batch.round_done.view(S, T_s)

        def time_limit_args() -> Dict[str, torch.Tensor]:
            if batch.trunc_indices is None:
                return {}
            assert batch.trunc_st is not None and batch.trunc_core is not None
            v = net.value(batch.trunc_st, h_temp=batch.trunc_core).reshape(-1).float()
            mask = torch.zeros_like(done_stream, dtype=torch.bool)
            values = torch.zeros_like(rew_stream, dtype=torch.float32)
            mask.view(-1).index_fill_(0, batch.trunc_indices, True)
            values.view(-1).index_copy_(0, batch.trunc_indices, v)
            return {"truncated": mask, "trunc_values": values}

        _, returns_0 = compute_segmented_gae(
            rew_stream,
            v_stream_0,
            done_stream,
            batch.tail_bootstrap,
            gamma=gamma,
            gae_lambda=gae_lambda,
            **time_limit_args(),
        )
        returns_flat = returns_0.reshape(N_c * C)

        # Detached flat features `[N_c * C, ...]` for fast `HLGaussCritic` classification epochs
        st_flat_det = {
            k: st_0[k].detach().reshape(N_c * C, -1)
            for k in ("self", "opp", "rel", "card", "weather", "enemy", "own_obj")
        }
        core_flat_det = core_0.detach().reshape(N_c * C, -1)

    # ------------------------------------------------------------------
    # Phase 2: Decoupled `HLGaussCritic` Classification Epochs + Fresh GAE Re-Computation
    # ------------------------------------------------------------------
    N_frames = N_c * C
    if batch.active_frame is not None:
        crit_valid_idx = torch.nonzero(batch.active_frame.reshape(N_frames).bool(), as_tuple=False).squeeze(-1)
        if crit_valid_idx.numel() == 0:
            crit_valid_idx = torch.arange(N_frames, device=dev, dtype=torch.long)
    else:
        crit_valid_idx = torch.arange(N_frames, device=dev, dtype=torch.long)
    N_crit = int(crit_valid_idx.numel())
    c_mb = max(256, min(N_crit, int(minibatch_chunks) * C))
    g_rng = torch.Generator(device="cpu").manual_seed(int(seed))
    critic_loss_first = 0.0
    critic_loss_last = 0.0

    for c_ep in range(max(1, int(critic_epochs))):
        perm_local = torch.randperm(N_crit, generator=g_rng).to(dev)
        perm_f = crit_valid_idx.index_select(0, perm_local)
        ep_losses = []
        for s0 in range(0, N_crit, c_mb):
            idx = perm_f[s0 : s0 + c_mb]
            st_sub = {k: v.index_select(0, idx) for k, v in st_flat_det.items()}
            h_sub = core_flat_det.index_select(0, idx)
            ret_sub = returns_flat.index_select(0, idx)

            critic_opt.zero_grad(set_to_none=True)
            v_logits = net.value_logits(st_sub, h_temp=h_sub)
            c_loss = net.critic.loss(v_logits, ret_sub)
            c_loss.backward()
            torch.nn.utils.clip_grad_norm_(net.critic.parameters(), float(grad_clip))
            critic_opt.step()
            ep_losses.append(float(c_loss.detach().item()))
        mean_cl = sum(ep_losses) / max(1, len(ep_losses))
        if c_ep == 0:
            critic_loss_first = mean_cl
        critic_loss_last = mean_cl

    with torch.no_grad():
        v_fresh_flat = net.value(st_flat_det, h_temp=core_flat_det)
        v_fresh_stream = v_fresh_flat.view(S, T_s)
        if (
            batch.tail_valid_mask is not None
            and batch.tail_st_det is not None
            and batch.tail_core_det is not None
        ):
            v_tail_all = net.value(batch.tail_st_det, h_temp=batch.tail_core_det)
            fresh_tail_boot = torch.where(
                batch.tail_valid_mask.bool(), v_tail_all, torch.zeros_like(batch.tail_bootstrap)
            )
        else:
            fresh_tail_boot = batch.tail_bootstrap
        adv_fresh_stream, returns_fresh_stream = compute_segmented_gae(
            rew_stream,
            v_fresh_stream,
            done_stream,
            fresh_tail_boot,
            gamma=gamma,
            gae_lambda=gae_lambda,
            **time_limit_args(),
        )
        ret_ev = returns_fresh_stream.reshape(N_frames).index_select(0, crit_valid_idx)
        val_ev = v_fresh_flat.index_select(0, crit_valid_idx)
        var_y = float(ret_ev.var().item()) if ret_ev.numel() > 1 else 0.0
        explained_var = (
            1.0 - float((ret_ev - val_ev).var().item()) / max(var_y, 1e-8)
            if var_y > 1e-8
            else 0.0
        )
        adv_chunks = adv_fresh_stream.reshape(N_c, C)
        if n_decisions > 1:
            act_adv = adv_chunks[batch.active_decision]
            adv_mean = act_adv.mean()
            adv_std = act_adv.std(unbiased=False) + 1e-6
            adv_chunks = (adv_chunks - adv_mean) / adv_std
        elif n_decisions == 1:
            adv_chunks = adv_chunks - adv_chunks[batch.active_decision].mean()

    if is_critic_warmup or n_decisions == 0 or int(actor_epochs) <= 0:
        return {
            "warmup_only": True,
            **probe, **head_ent, "alpha_ent_bound": entropy_ctrl.alpha_bound,
            "secondary_forward_kl": 0.0, "kl_regularizer": 0.0,
            "decisions": n_decisions,
            "frames": N_frames,
            "init_lp_diff": round(init_lp_diff, 6),
            "critic_loss_first": round(critic_loss_first, 5),
            "critic_loss_last": round(critic_loss_last, 5),
            "explained_var": round(explained_var, 4),
            "policy_loss": 0.0,
            "forward_kl": 0.0,
            "approx_kl_k3": 0.0,
            "clip_frac": 0.0,
            "entropy": round(init_entropy, 4),
            "alpha_ent": round(entropy_ctrl.alpha, 6),
            "target_entropy": round(entropy_ctrl.target_entropy or 0.0, 4),
            "actor_epochs_done": 0,
        }

    # ------------------------------------------------------------------
    # Phase 3: Recurrent Actor Clipped Surrogate + Threat-Weighted Forward KL + Adaptive Entropy
    # ------------------------------------------------------------------
    mb_c = max(1, min(N_c, int(minibatch_chunks)))
    cur_alpha = entropy_ctrl.alpha
    pol_losses: list[float] = []
    fkl_vals: list[float] = []
    secondary_vals = []
    penalty_vals = []
    actor_params = [p for n, p in net.named_parameters() if not n.startswith("critic.")]
    fkl_parts_acc: Dict[str, list[float]] = {k: [] for k in ("kl_intent", "kl_dir", "kl_btn", "kl_trig", "kl_hold")}
    k3_vals: list[float] = []
    max_k3_seen = 0.0
    clip_fracs: list[float] = []
    ent_vals: list[float] = []
    grad_norms: list[float] = []
    actor_epochs_done = 0
    kl_stopped = False

    def _slice_state(st_b: LiveStateVNext, c_idx: torch.Tensor) -> LiveStateVNext:
        h_s = st_b.rglru_h.index_select(0, c_idx)
        kv_s = None
        if st_b.kv_cache is not None:
            kr, vr, vm, si = st_b.kv_cache
            kv_s = (
                kr.index_select(0, c_idx),
                vr.index_select(0, c_idx),
                vm.index_select(0, c_idx),
                si.index_select(0, c_idx),
            )
        return LiveStateVNext(rglru_h=h_s, kv_cache=kv_s)

    def actor_terms(c_idx, act_sub, *, measuring=False):
        x_sub = {k: v.index_select(0, c_idx) for k, v in batch.x_chunks.items()}
        st_sub = _slice_state(batch.init_state, c_idx)
        rm_sub = batch.reset_mask.index_select(0, c_idx)
        rrm_sub = batch.round_reset_mask.index_select(0, c_idx)

        core_sub, _, _, _ = net.forward_sequence(
            x_sub,
            extra_dropout_p=0.0,
            reset_mask=rm_sub,
            round_reset_mask=rrm_sub,
            state_init=st_sub,
            return_state=False,
        )

        f_cur_a = core_sub[act_sub]
        iy_a = batch.intent.index_select(0, c_idx)[act_sub]
        dy_a = batch.direction.index_select(0, c_idx)[act_sub]
        by_a = batch.buttons.index_select(0, c_idx)[act_sub]
        tr_a = batch.trig.index_select(0, c_idx)[act_sub]
        hy_a = batch.hold.index_select(0, c_idx)[act_sub]
        lock_a = batch.charge_lock_btn.index_select(0, c_idx)[act_sub]
        old_lp_a = batch.old_log_prob.index_select(0, c_idx)[act_sub]
        adv_norm = adv_chunks.index_select(0, c_idx)[act_sub]
        thr_a = batch.defense_threat.index_select(0, c_idx)[act_sub]

        new_lp, ent_a = net.evaluate_actions(
            f_cur_a,
            iy_a,
            dy_a,
            by_a,
            tr_a,
            hy_a,
            charge_lock_btn=lock_a,
            charge_continue_threshold=charge_continue_threshold,
        )
        log_ratio = (new_lp - old_lp_a).clamp(-20.0, 20.0)
        ratio = log_ratio.exp()
        if not measuring:
            k3 = float(((ratio - 1.0) - log_ratio).detach().mean().item())
            if target_kl > 0.0 and k3 > 2.5 * float(target_kl):
                return k3, None
        surr1 = ratio * adv_norm
        surr2 = ratio.clamp(1.0 - float(clip_eps), 1.0 + float(clip_eps)) * adv_norm
        surrogate_loss = -torch.minimum(surr1, surr2).mean()

        def teacher_term(teacher, core):
            return compute_tree_forward_kl(
                net, teacher, f_cur_a, core.index_select(0,c_idx)[act_sub],
                iy_a, dy_a, by_a, tr_a, charge_lock_btn=lock_a,
                charge_continue_threshold=charge_continue_threshold)

        zero = surrogate_loss.new_zeros(())
        fkl_elem, fkl_parts = teacher_term(anchor_net, anc_core_all) if kl_coef else (zero,{})
        secondary = teacher_term(secondary_kl_net, batch.secondary_anchor_core)[0] if secondary_kl_coef else zero
        penalty = weighted_kl(fkl_elem, secondary, kl_coef, secondary_kl_coef, thr_a, kl_threat_scale)

        if measuring:
            return gradient_probe(surrogate_loss, penalty, actor_params)
        return k3, (surrogate_loss, penalty, ent_a.mean(), fkl_elem, fkl_parts, secondary, ratio)

    for a_ep in range(int(actor_epochs)):
        perm_c = torch.randperm(N_c, generator=g_rng).to(dev)
        ep_k3: list[float] = []
        for c0 in range(0, N_c, mb_c):
            c_idx = perm_c[c0 : c0 + mb_c]
            act_sub = batch.active_decision.index_select(0, c_idx)
            if not bool(act_sub.any()):
                continue

            actor_opt.zero_grad(set_to_none=True)
            k3, terms = actor_terms(c_idx, act_sub)
            max_k3_seen = max(max_k3_seen, k3)
            if terms is None:
                kl_stopped = True
                break
            surrogate_loss, penalty, ent_mean, fkl_elem, fkl_parts, secondary, ratio = terms
            if not pol_losses:
                # 探针仅重放一个有决策的完整时序块，保留真实记忆和优势，避免二次反传整批。
                probe = _probe_chunk(actor_terms, c_idx, act_sub)
            actor_loss = surrogate_loss + penalty - float(cur_alpha) * ent_mean
            actor_loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(actor_params, float(grad_clip)).item())
            actor_opt.step()

            pol_losses.append(float(surrogate_loss.detach().item()))
            fkl_vals.append(float(fkl_elem.detach().mean().item()) if kl_coef else 0.)
            if secondary_kl_coef:
                secondary_vals.append(secondary.detach().mean())
            penalty_vals.append(penalty.detach())
            for pk_name, pv_t in fkl_parts.items():
                fkl_parts_acc[pk_name].append(float(pv_t.mean().item()))
            k3_vals.append(k3)
            ep_k3.append(k3)
            clip_fracs.append(float(((ratio - 1.0).abs() > float(clip_eps)).float().mean().item()))
            ent_vals.append(float(ent_mean.detach().item()))
            grad_norms.append(gn)

        actor_epochs_done = a_ep + 1
        if kl_stopped or (target_kl > 0.0 and ep_k3 and (sum(ep_k3) / len(ep_k3)) > 1.5 * float(target_kl)):
            kl_stopped = True
            break

    mean_ent = sum(ent_vals) / max(1, len(ent_vals)) if ent_vals else init_entropy
    new_alpha = entropy_ctrl.update(mean_ent) if pol_losses else entropy_ctrl.alpha

    return {
        "warmup_only": False,
        **probe, **head_ent, "alpha_ent_bound": entropy_ctrl.alpha_bound,
        "secondary_forward_kl": float(torch.stack(secondary_vals).mean()) if secondary_vals else 0.,
        "kl_regularizer": float(torch.stack(penalty_vals).mean()) if penalty_vals else 0.,
        "decisions": n_decisions,
        "frames": N_frames,
        "init_lp_diff": round(init_lp_diff, 6),
        "critic_loss_first": round(critic_loss_first, 5),
        "critic_loss_last": round(critic_loss_last, 5),
        "explained_var": round(explained_var, 4),
        "policy_loss": round(sum(pol_losses) / max(1, len(pol_losses)), 5),
        "forward_kl": round(sum(fkl_vals) / max(1, len(fkl_vals)), 5),
        **{k: round(sum(v) / max(1, len(v)), 5) for k, v in fkl_parts_acc.items() if v or not kl_coef},
        "approx_kl_k3": round(sum(k3_vals) / max(1, len(k3_vals)), 6),
        "max_kl_k3": round(max_k3_seen, 6),
        "clip_frac": round(sum(clip_fracs) / max(1, len(clip_fracs)), 4),
        "entropy": round(mean_ent, 4),
        "alpha_ent": round(new_alpha, 6),
        "target_entropy": round(entropy_ctrl.target_entropy or 0.0, 4),
        "actor_grad_norm": round(sum(grad_norms) / max(1, len(grad_norms)), 4),
        "actor_epochs_done": actor_epochs_done,
        "kl_early_stopped": kl_stopped,
    }
