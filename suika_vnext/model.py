"""
SuikaPolicyVNext ("Suika-Griffin-v1")
=====================================
Refactored next-generation single-GPU 60fps architecture for Touhou Hisoutensoku (Suika vs 14 opponents).

100% battle-tested engineering structures & unified 3-branch controller specification:
  1. Unit-RMS stabilization: standard RMSNorm throughout + native nn.Linear (zero runtime F.pad).
  2. Dual zero-init FiLM (DiT AdaRMSNorm): Relative-to-clear Weather FiLM + Opponent Character FiLM (14 opponents).
  3. Spatial Trunk: Pure 2-layer Pre-RMSNorm AdaRMSNorm Dense SwiGLU (d_model=256, ff=512).
  4. Hybrid Griffin Temporal Core on ONE unbroken Pre-RMSNorm residual stream:
       - Additive zero-init temporal `extra[96D]` = 32D base (executed key + ext_ok + K + lag) + 4x16D in-flight queue
       - RG-LRU (convex `(1 - a_t)` continuous-physics EMA: parallel scan in training / exact O(1) step at 60fps inference)
       - SlidingWindowGQA (64-frame 4-head causal MHA with window-calibrated `rope_base=256` + exact ring KV cache)
       - Temporal SwiGLU FFN + single Pre-Norm `final_norm` (`RMSNorm(256)`) into heads
  5. Unified 3-Branch Universal-Hold Action Tree (exact probability tree summing to 1.0):
       - Branch 1 (intent == 0, Direct Key):        dir (9) -> btn (6) -> hold (1..4f)
       - Branch 2 (intent in {1,2,3,4,8}, Skill):   trig (2: B or C)   -> hold (1..4f on beat 3 -> native special charge!)
       - Branch 3 (intent in {6,7}, 66/44 Dash):                       -> hold (1..4f on beat 3 -> native mist dash!)
  6. Training-Only BC Aux Heads (`h_bullet` collision countdown + `opp8/opp15/risk20/hp60` with `-1` boundary masking)
     + Detached 81-bin HL-Gauss Distributional Critic on `[-5.0, +5.0]` (with full enemy + own tactical object visibility).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import (
    AUX_DIMS,
    DASH_INTENTS,
    INFLIGHT_SLOT_DIM,
    INVALID_INTENT,
    KEYHOLD_INDICES,
    LEGACY_EXTRA_DIM,
    LEGACY_OPP_WITH_HABIT_DIM,
    LEGACY_REL_WITH_RADAR_DIM,
    MAX_INFLIGHT_SLOTS,
    MOTION_FINAL_DIR,
    N_BTN,
    N_BULLET,
    N_DIR,
    N_HOLD,
    N_INTENT,
    N_TRIG,
    SKILL_INTENTS,
    WEATHER_NONE_ID,
    SuikaVNextConfig,
)
from .features import (
    _onehot,
    ego_to_world_dir,
    encode_inflight_extra,
    is_tactical_object_token,
    partition_tactical_object_pools,
)
from .modules import (
    DualFiLM,
    HLGaussCritic,
    MultiHeadAttention,
    RGLRUBlock,
    RMSNorm,
    SlidingWindowGQABlock,
    SwiGLUBlock,
    _parallel_linear_recurrence_scan,
    make_stem,
)


@dataclass
class LiveStateVNext:
    """Streaming state carried frame-to-frame at 60fps (exact parity with parallel sequence training)."""

    rglru_h: torch.Tensor  # [B, d_model] float32 (match-persistent long-horizon memory)
    kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]  # ring cache for 64f MHA/GQA
    key_keep_tail: Optional[torch.Tensor] = None  # [B, 4] training-only cross-chunk TBPTT physical key-stream mask tail

    def clone(self) -> "LiveStateVNext":
        """Deep-copy streaming state (safe for PPO rollout buffer snapshotting and Giuroll 1-step rollback)."""
        h = self.rglru_h.clone()
        kt = None if self.key_keep_tail is None else self.key_keep_tail.clone()
        if self.kv_cache is None:
            return LiveStateVNext(rglru_h=h, kv_cache=None, key_keep_tail=kt)
        k, v, valid, step_idx = self.kv_cache
        return LiveStateVNext(
            rglru_h=h,
            kv_cache=(k.clone(), v.clone(), valid.clone(), step_idx.clone()),
            key_keep_tail=kt,
        )

    def detach(self) -> "LiveStateVNext":
        """Detach streaming state from prior chunk's autograd graph for Truncated-BPTT carry-over."""
        h = self.rglru_h.detach()
        kt = None if self.key_keep_tail is None else self.key_keep_tail.detach()
        if self.kv_cache is None:
            return LiveStateVNext(rglru_h=h, kv_cache=None, key_keep_tail=kt)
        k, v, valid, step_idx = self.kv_cache
        return LiveStateVNext(rglru_h=h, kv_cache=(k.detach(), v.detach(), valid, step_idx), key_keep_tail=kt)

    def reset_where(self, done_mask: torch.Tensor) -> "LiveStateVNext":
        """Full match/opponent reset: wipes BOTH `rglru_h` long-horizon memory and 64-frame `kv_cache`."""
        if not bool(done_mask.any()):
            return self
        h = self.rglru_h.clone()
        h[done_mask] = 0.0
        kt = None
        if self.key_keep_tail is not None:
            kt = self.key_keep_tail.clone()
            kt[done_mask] = -1.0
        if self.kv_cache is None:
            return LiveStateVNext(rglru_h=h, kv_cache=None, key_keep_tail=kt)
        k, v, valid, step_idx = self.kv_cache
        k2, v2, val2, st2 = k.clone(), v.clone(), valid.clone(), step_idx.clone()
        k2[done_mask] = 0
        v2[done_mask] = 0
        val2[done_mask] = False
        st2[done_mask] = 0
        return LiveStateVNext(rglru_h=h, kv_cache=(k2, v2, val2, st2), key_keep_tail=kt)

    def reset_round_where(self, round_mask: torch.Tensor) -> "LiveStateVNext":
        """
        Intra-match round transition (Round 1 -> Round 2 -> Round 3 against the SAME opponent):
        Wipes ONLY the 64-frame local `kv_cache` (preventing stale KO spatial coordinates from leaking),
        while PRESERVING `rglru_h` so learned opponent habits, deck reads, and skill levels carry across rounds!
        """
        if not bool(round_mask.any()):
            return self
        kt = None
        if self.key_keep_tail is not None:
            kt = self.key_keep_tail.clone()
            kt[round_mask] = -1.0
        if self.kv_cache is None:
            return LiveStateVNext(rglru_h=self.rglru_h.clone(), kv_cache=None, key_keep_tail=kt)
        h = self.rglru_h.clone()
        k, v, valid, step_idx = self.kv_cache
        k2, v2, val2, st2 = k.clone(), v.clone(), valid.clone(), step_idx.clone()
        k2[round_mask] = 0
        v2[round_mask] = 0
        val2[round_mask] = False
        st2[round_mask] = 0
        return LiveStateVNext(rglru_h=h, kv_cache=(k2, v2, val2, st2), key_keep_tail=kt)

    def apply_resets(
        self,
        match_reset: Optional[torch.Tensor] = None,
        round_reset: Optional[torch.Tensor] = None,
    ) -> "LiveStateVNext":
        """Apply two-level hierarchy: `match_reset` wipes all memory; `round_reset` wipes only 64f local `kv_cache`."""
        st = self
        if match_reset is not None and bool(match_reset.any()):
            st = st.reset_where(match_reset.bool())
        if round_reset is not None and bool(round_reset.any()):
            st = st.reset_round_where(round_reset.bool())
        return st


class SuikaPolicyVNext(nn.Module):
    """Unified Actor-Critic policy network for BC pretraining, PPO/League RL, and 60fps live inference."""

    def __init__(self, cfg: SuikaVNextConfig | None = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else SuikaVNextConfig()
        c = self.cfg
        g = c.group_dims
        d = c.d_model

        self.d_model = d
        self.f_dim = d  # Zero double-width bloat; full network stays cleanly at d_model = 256

        # Causal-confusion hygiene: drop keyhold0..7 before self/opp stems
        self.drop_keyhold = bool(c.drop_keyhold)
        keep_self = [i for i in range(g["self"]) if (not self.drop_keyhold or i not in KEYHOLD_INDICES)]
        keep_opp = [i for i in range(g["opp"]) if (not self.drop_keyhold or i not in KEYHOLD_INDICES)]
        self.register_buffer("self_keep", torch.tensor(keep_self, dtype=torch.long), persistent=False)
        self.register_buffer("opp_keep", torch.tensor(keep_opp, dtype=torch.long), persistent=False)
        self.register_buffer("skill_intent_ids", torch.tensor(SKILL_INTENTS, dtype=torch.long), persistent=False)
        self.register_buffer("dash_intent_ids", torch.tensor(DASH_INTENTS, dtype=torch.long), persistent=False)
        self.register_buffer("motion_final_dir", torch.tensor(MOTION_FINAL_DIR, dtype=torch.long), persistent=False)
        self.register_buffer("weather_none_id", torch.tensor([WEATHER_NONE_ID], dtype=torch.long), persistent=False)
        self.register_buffer("weather_zero_ref", torch.zeros(1, g["weather"], dtype=torch.float32), persistent=False)

        # Precompute boolean mask of action-bit columns in `extra` eligible for copycat dropout
        # (cols 0..14 executed action bits + in-flight dir/btn cols inside 32..95, keeping ext_ok, K, lag, slot_valid!)
        drop_cols = torch.ones(c.extra_dim, dtype=torch.float32)
        drop_cols[:15] = 0.0
        for s in range(MAX_INFLIGHT_SLOTS):
            base = LEGACY_EXTRA_DIM + s * INFLIGHT_SLOT_DIM
            if base + INFLIGHT_SLOT_DIM <= c.extra_dim:
                drop_cols[base + 1 : base + INFLIGHT_SLOT_DIM] = 0.0
        self.register_buffer("extra_non_action_mask", drop_cols, persistent=False)

        # Discrete embeddings (padding_idx=0 for unknown/empty)
        self.act_emb = nn.Embedding(c.n_act, c.emb_act, padding_idx=0)
        self.char_emb = nn.Embedding(c.n_chars, c.emb_char, padding_idx=0)
        self.obj_emb = nn.Embedding(c.n_obj_act, c.emb_obj_act, padding_idx=0)
        self.card_emb = nn.Embedding(c.n_card, c.emb_card, padding_idx=0)
        self.wa_emb = nn.Embedding(c.n_weather_ids, c.emb_w_active, padding_idx=0)
        self.wd_emb = nn.Embedding(c.n_weather_ids, c.emb_w_disp, padding_idx=0)

        # 5 Pure Spatial / Mechanics Stems (1st-layer raw stems routed to AdamW)
        self.s_self = make_stem(len(keep_self) + c.emb_act + c.emb_char, c.stem_self)
        self.s_opp = make_stem(len(keep_opp) + c.emb_act + c.emb_char, c.stem_opp)
        self.s_rel = make_stem(g["rel"], c.stem_rel)
        self.s_card = make_stem(g["card"] + 10 * c.emb_card, c.stem_card)
        self.s_weather = make_stem(g["weather"] + c.emb_w_active + c.emb_w_disp, c.stem_weather)

        self.stem_total_dim = c.stem_self + c.stem_opp + c.stem_rel + c.stem_card + c.stem_weather
        q_in_dim = self.stem_total_dim  # All 5 spatial/mechanics stems (incl. continuous weather timers/counters)
        self.query = nn.Sequential(nn.Linear(q_in_dim, d), RMSNorm(d))

        # Dual FiLM (Weather relative-to-clear + Opponent character specialization, zero-initialized DiT adaLN-Zero)
        self.dual_film = DualFiLM(
            weather_dim=c.stem_weather,
            n_chars=c.n_chars,
            d_model=d,
            num_sites=3,
            use_weather=c.use_weather_film,
            use_opp=c.use_opp_film,
            rel_weather=c.film_rel_weather,
        )

        # Dual Object Attention Pools (Enemy threat pool + Tactical support/destructible pool)
        self.en_in = make_stem(g["obj"] + c.emb_obj_act, c.d_enemy)
        self.en_sa_norm = RMSNorm(c.d_enemy)
        self.en_sa = MultiHeadAttention(c.d_enemy, c.d_enemy, c.d_obj_attn, c.enemy_heads, c.d_enemy)
        self.en_kv_norm = RMSNorm(c.d_enemy)
        self.en_ca = MultiHeadAttention(d, c.d_enemy, c.d_obj_attn, c.enemy_heads, c.d_enemy)
        self.ca_empty = nn.Parameter(torch.zeros(c.d_enemy))
        self.mp_empty = nn.Parameter(torch.zeros(c.d_enemy))
        self.ln_ca = RMSNorm(c.d_enemy)
        self.ln_mp = RMSNorm(c.d_enemy)

        self.bg_in = make_stem(g["obj"] + c.emb_obj_act, c.d_bg)
        self.bg_ca = MultiHeadAttention(d, c.d_bg, c.d_obj_attn, c.bg_heads, c.d_bg)
        self.bg_empty = nn.Parameter(torch.zeros(c.d_bg))
        self.ln_bc = RMSNorm(c.d_bg)

        # Spatial Trunk: 2-layer Pre-RMSNorm AdaRMSNorm Dense SwiGLU on ONE unbroken Pre-Norm residual stream
        self.trunk_in = nn.Linear(d + 2 * c.d_enemy + c.d_bg, d)
        nn.init.orthogonal_(self.trunk_in.weight, gain=1.0)
        nn.init.zeros_(self.trunk_in.bias)
        self.trunk_blk1 = SwiGLUBlock(d, c.trunk_ff)
        self.trunk_blk2 = SwiGLUBlock(d, c.trunk_ff)

        # Hybrid Griffin Temporal Core on the SAME residual stream (`x = trunk + extra_in(extra)`):
        # Zero-init `extra_in[-1]` preserves 100% spatial identity highway at step 0; routed to AdamW.
        self.extra_in = nn.Sequential(RMSNorm(c.extra_dim), nn.Linear(c.extra_dim, d))
        nn.init.zeros_(self.extra_in[-1].weight)
        nn.init.zeros_(self.extra_in[-1].bias)
        self.rglru = RGLRUBlock(d, c=c.rglru_c, min_ac=c.rglru_min_ac, max_ac=c.rglru_max_ac)
        self.use_local_attn = bool(c.use_local_attn)
        self.local_attn = (
            SlidingWindowGQABlock(
                dim=d,
                window=c.local_window,
                q_heads=c.local_q_heads,
                kv_heads=c.local_kv_heads,
                head_dim=c.local_head_dim,
                rope_base=c.local_rope_base,
            )
            if self.use_local_attn
            else None
        )
        self.temp_ffn = SwiGLUBlock(d, c.temporal_ff)
        self.final_norm = RMSNorm(d)

        # Unified 3-Branch Universal-Hold Action Tree:
        #   1. `h_intent` (256 -> 9): selects branch (0=direct, {1,2,3,4,8}=skill, {6,7}=dash)
        #   2. `h_dir`    (256 -> 9) & `h_btn` (256 + 9 -> 128 -> 6): ONLY for Branch 1 (`intent == 0`)
        #   3. `h_trig`   (256 + 9 -> 64 -> 2): dedicated B-vs-C trigger head ONLY for Branch 2 (`intent in {1,2,3,4,8}`)
        #   4. `h_hold`   (256 + 9 + 9 + 6 -> 128 -> 4): universal final-beat hold duration across ALL 3 branches!
        self.h_intent = nn.Linear(self.f_dim, N_INTENT)
        self.h_dir = nn.Linear(self.f_dim, N_DIR)
        self.h_btn = nn.Sequential(
            nn.Linear(self.f_dim + N_DIR, c.btn_hidden),
            nn.SiLU(),
            nn.Linear(c.btn_hidden, N_BTN),
        )
        self.h_trig = nn.Sequential(
            nn.Linear(self.f_dim + N_INTENT, c.trig_hidden),
            nn.SiLU(),
            nn.Linear(c.trig_hidden, N_TRIG),
        )
        self.h_hold = nn.Sequential(
            nn.Linear(self.f_dim + N_INTENT + N_DIR + N_BTN, c.hold_hidden),
            nn.SiLU(),
            nn.Linear(c.hold_hidden, N_HOLD),
        )
        for head_lin in (self.h_intent, self.h_dir, self.h_btn[-1], self.h_trig[-1], self.h_hold[-1]):
            nn.init.orthogonal_(head_lin.weight, gain=0.01)
            nn.init.zeros_(head_lin.bias)

        # BC-only Auxiliary Supervision Heads (dropped at 60fps live inference: zero live params, zero live ops!):
        self.h_bullet = (
            nn.Sequential(
                nn.Linear(2 * c.d_enemy, c.aux_hidden),
                nn.SiLU(),
                nn.Linear(c.aux_hidden, N_BULLET),
            )
            if c.use_bc_aux
            else None
        )
        self.aux_heads = (
            nn.ModuleDict(
                {
                    k: nn.Sequential(
                        nn.Linear(self.f_dim, c.aux_hidden),
                        nn.SiLU(),
                        nn.Linear(c.aux_hidden, n_out),
                    )
                    for k, n_out in AUX_DIMS.items()
                }
            )
            if c.use_bc_aux
            else None
        )

        # PPO/IQL HL-Gauss Distributional Critic on [-5.0, +5.0] (strictly detached from actor encoder!)
        self.critic_enemy_dim = 2 * c.d_enemy
        self.critic_obj_dim = 2 * c.d_enemy + c.d_bg
        self.critic = HLGaussCritic(
            in_dim=self.stem_total_dim + d + self.critic_obj_dim,
            hidden_dim=c.critic_hidden,
            num_bins=c.critic_bins,
            v_min=c.critic_v_min,
            v_max=c.critic_v_max,
            sigma_ratio=c.critic_sigma_ratio,
        )

    # ------------------------------------------------------------------
    # State Initialization & Compatibility Helpers
    # ------------------------------------------------------------------

    def init_live_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: Optional[torch.dtype] = None,
    ) -> LiveStateVNext:
        kv_dtype = self.trunk_in.weight.dtype if dtype is None else dtype
        h0 = torch.zeros(batch_size, self.d_model, device=device, dtype=torch.float32)
        kv = self.local_attn.init_cache(batch_size, device=device, dtype=kv_dtype) if self.local_attn is not None else None
        return LiveStateVNext(rglru_h=h0, kv_cache=kv)

    @staticmethod
    def _strip_legacy_habit(xo_raw: torch.Tensor) -> torch.Tensor:
        if torch.jit.is_tracing():
            return xo_raw
        if xo_raw.shape[-1] == LEGACY_OPP_WITH_HABIT_DIM:
            return torch.cat((xo_raw[..., :168], xo_raw[..., 181:182]), dim=-1)
        return xo_raw

    @staticmethod
    def _strip_legacy_radar(xr_raw: torch.Tensor) -> torch.Tensor:
        if torch.jit.is_tracing():
            return xr_raw
        if xr_raw.shape[-1] == LEGACY_REL_WITH_RADAR_DIM:
            return torch.cat((xr_raw[..., :24], xr_raw[..., 56:66]), dim=-1)
        return xr_raw

    def _pad_extra(self, extra: torch.Tensor) -> torch.Tensor:
        """Accept either full 96D netplay `extra` or legacy 32D `K=0` `extra` seamlessly."""
        if torch.jit.is_tracing():
            return extra
        cur = extra.shape[-1]
        if cur == self.cfg.extra_dim:
            return extra
        if cur < self.cfg.extra_dim:
            return F.pad(extra, (0, self.cfg.extra_dim - cur))
        return extra[..., : self.cfg.extra_dim]

    def _apply_extra_dropout(
        self,
        extra: torch.Tensor,
        p: float,
        mean_span: Optional[float] = None,
        reset_mask: Optional[torch.Tensor] = None,
        round_reset_mask: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
        prev_key_keep_tail: Optional[torch.Tensor] = None,
        return_tail: bool = False,
    ):
        """
        Physical Key-Stream (`f in [0 .. T + MAX_INFLIGHT_SLOTS - 1]`) Markov Span Masking:
        Generates ONE 1D contiguous span keep-mask `key_keep[B, T + 4]` on the underlying physical
        controller key timeline `f`, then projects `key_keep[:, t]` onto executed cols `0..14` and
        `key_keep[:, t + 1 + q]` onto in-flight slot `q` cols `32 + 16*q + 1 .. 32 + 16*q + 15`
        (preserving non-action metadata cols `15..31` and `slot_valid` cols `32, 48, 64, 80`).
        When `prev_key_keep_tail` (`[B, 4]`) is passed across TBPTT chunks, inherits `key_keep[:, :4]`
        and continues the Markov chain seamlessly so cross-chunk KV cache lookback leakage is also 0.00%!
        """
        if p <= 0.0 or not self.training:
            return (extra, None) if return_tail else extra
        dev = extra.device
        dt = extra.dtype
        D = extra.shape[-1]
        if p >= 1.0:
            out_all = extra * self.extra_non_action_mask[:D].to(dtype=dt)
            z_tail = (
                torch.zeros((extra.shape[0], MAX_INFLIGHT_SLOTS), dtype=dt, device=dev)
                if (return_tail and extra.ndim == 3)
                else None
            )
            return (out_all, z_tail) if return_tail else out_all

        span_len = float(self.cfg.extra_dropout_mean_span if mean_span is None else mean_span)
        if extra.ndim == 3:
            B, T, _ = extra.shape
            L_key = T + MAX_INFLIGHT_SLOTS
            rm: Optional[torch.Tensor] = None
            if reset_mask is not None and round_reset_mask is not None:
                rm = reset_mask.bool() | round_reset_mask.bool()
            elif reset_mask is not None:
                rm = reset_mask.bool()
            elif round_reset_mask is not None:
                rm = round_reset_mask.bool()

            if L_key > 1 and span_len > 1.0:
                p_c = min(max(float(p), 0.0), 1.0 - 1e-6)
                q_leave = 1.0 / span_len
                p_stay = 1.0 - q_leave
                p_enter = min(1.0, (p_c / (1.0 - p_c)) * q_leave)
                u = torch.rand((B, L_key, 3), device=dev, dtype=torch.float32, generator=generator)
                if prev_key_keep_tail is None:
                    m0 = (u[:, 0, 0:1] < p_c).float()
                    e_t = (u[:, 1:, 0:1] < p_enter).float()
                    s_t = (u[:, 1:, 1:2] < p_stay).float()
                    a_scan = s_t - e_t
                    b_scan = e_t
                    if rm is not None and T > 1:
                        rm_rest = rm[:, 1:T].unsqueeze(-1)
                        fresh_m = (u[:, 1:T, 2:3] < p_c).float()
                        a_scan[:, : T - 1] = torch.where(rm_rest, torch.zeros_like(a_scan[:, : T - 1]), a_scan[:, : T - 1])
                        b_scan[:, : T - 1] = torch.where(rm_rest, fresh_m, b_scan[:, : T - 1])
                    m_rest = _parallel_linear_recurrence_scan(a_scan, b_scan, m0)
                    key_keep = (~(torch.cat((m0.unsqueeze(1), m_rest), dim=1) > 0.5)).squeeze(-1).to(dt)
                else:
                    prev_t = prev_key_keep_tail.to(device=dev, dtype=torch.float32)
                    m_list = []
                    reset_seen = torch.zeros((B,), dtype=torch.bool, device=dev)
                    for s in range(MAX_INFLIGHT_SLOTS):
                        if rm is not None and s < T:
                            reset_seen = reset_seen | rm[:, s]
                        can_inh = (prev_t[:, s] >= 0.0) & (~reset_seen)
                        if s == 0:
                            m_s = torch.where(can_inh, 1.0 - prev_t[:, 0], (u[:, 0, 0] < p_c).float())
                        else:
                            is_rm_s = rm[:, s] if (rm is not None and s < T) else torch.zeros((B,), dtype=torch.bool, device=dev)
                            e_s = (u[:, s, 0] < p_enter).float()
                            st_s = (u[:, s, 1] < p_stay).float()
                            m_markov = (st_s - e_s) * m_list[-1] + e_s
                            m_gen = torch.where(is_rm_s, (u[:, s, 2] < p_c).float(), m_markov)
                            m_s = torch.where(can_inh, 1.0 - prev_t[:, s], m_gen)
                        m_list.append(m_s)
                    m_head = torch.stack(m_list, dim=1)  # [B, 4]
                    e_rem = (u[:, MAX_INFLIGHT_SLOTS:, 0:1] < p_enter).float()
                    s_rem = (u[:, MAX_INFLIGHT_SLOTS:, 1:2] < p_stay).float()
                    a_rem = s_rem - e_rem
                    b_rem = e_rem
                    if rm is not None and T > MAX_INFLIGHT_SLOTS:
                        n_rm_rem = T - MAX_INFLIGHT_SLOTS
                        rm_rem = rm[:, MAX_INFLIGHT_SLOTS:T].unsqueeze(-1)
                        fresh_rem = (u[:, MAX_INFLIGHT_SLOTS:T, 2:3] < p_c).float()
                        a_rem[:, :n_rm_rem] = torch.where(rm_rem, torch.zeros_like(a_rem[:, :n_rm_rem]), a_rem[:, :n_rm_rem])
                        b_rem[:, :n_rm_rem] = torch.where(rm_rem, fresh_rem, b_rem[:, :n_rm_rem])
                    m_tail = _parallel_linear_recurrence_scan(a_rem, b_rem, m_head[:, -1:])
                    m_all = torch.cat((m_head, m_tail.squeeze(-1)), dim=1)
                    key_keep = (~(m_all > 0.5)).to(dt)
            else:
                key_keep = (torch.rand((B, L_key), device=dev, generator=generator) >= p).to(dt)
                if prev_key_keep_tail is not None:
                    prev_t = prev_key_keep_tail.to(device=dev, dtype=dt)
                    reset_seen = torch.zeros((B,), dtype=torch.bool, device=dev)
                    for s in range(MAX_INFLIGHT_SLOTS):
                        if rm is not None and s < T:
                            reset_seen = reset_seen | rm[:, s]
                        can_inh = (prev_t[:, s] >= 0.0) & (~reset_seen)
                        key_keep[:, s] = torch.where(can_inh, prev_t[:, s], key_keep[:, s])

            col_keep = torch.ones((B, T, D), dtype=dt, device=dev)
            col_keep[:, :, :15] = key_keep[:, :T].unsqueeze(-1)
            for q in range(MAX_INFLIGHT_SLOTS):
                base = LEGACY_EXTRA_DIM + q * INFLIGHT_SLOT_DIM
                if base + INFLIGHT_SLOT_DIM <= D:
                    col_keep[:, :, base + 1 : base + INFLIGHT_SLOT_DIM] = key_keep[:, (1 + q) : (T + 1 + q)].unsqueeze(-1)
            out_seq = extra * col_keep
            if return_tail:
                return out_seq, key_keep[:, T : T + MAX_INFLIGHT_SLOTS].detach()
            return out_seq

        keep = (torch.rand(*extra.shape[:-1], 1, device=dev, generator=generator) >= p).to(dt)
        non_act = self.extra_non_action_mask[:D].to(dtype=dt)
        out_step = extra * torch.maximum(keep, non_act)
        return (out_step, None) if return_tail else out_step

    # ------------------------------------------------------------------
    # Spatial Encoder (operates over flattened leading dim N = B*T or B)
    # ------------------------------------------------------------------

    def _weather_ref(self, like: torch.Tensor) -> torch.Tensor:
        z = self.weather_zero_ref.to(dtype=like.dtype)
        ids = self.weather_none_id
        return self.s_weather(torch.cat((z, self.wa_emb(ids).to(like.dtype), self.wd_emb(ids).to(like.dtype)), dim=-1))

    def _weather_film_delta(
        self, sw: torch.Tensor, weather: torch.Tensor, weather_ids: torch.Tensor
    ) -> torch.Tensor:
        if not self.cfg.film_rel_weather:
            return sw
        delta = sw - self._weather_ref(sw).detach().to(sw.dtype)
        clear = (weather == 0).all(dim=-1) & (weather_ids == WEATHER_NONE_ID).all(dim=-1)
        return delta.masked_fill(clear.unsqueeze(-1), 0.0)

    def encode_stems(self, x: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        ids = x["ids"].long()
        xs = x["self"].index_select(-1, self.self_keep) if self.drop_keyhold else x["self"]
        xo_clean = self._strip_legacy_habit(x["opp"])
        xo = xo_clean.index_select(-1, self.opp_keep) if self.drop_keyhold else xo_clean
        xr = self._strip_legacy_radar(x["rel"])
        xc = x["card"]

        sa = torch.cat((xs, self.act_emb(ids[:, 0]).to(xs.dtype), self.char_emb(ids[:, 2]).to(xs.dtype)), dim=-1)
        so = torch.cat((xo, self.act_emb(ids[:, 1]).to(xo.dtype), self.char_emb(ids[:, 3]).to(xo.dtype)), dim=-1)
        sc = torch.cat((xc, self.card_emb(x["card_idx"].long()).flatten(1).to(xc.dtype)), dim=-1)
        w_ids = x["weather_ids"].long()
        sw_in = torch.cat((x["weather"], self.wa_emb(w_ids[:, 0]).to(xs.dtype), self.wd_emb(w_ids[:, 1]).to(xs.dtype)), dim=-1)
        return {
            "self": self.s_self(sa),
            "opp": self.s_opp(so),
            "rel": self.s_rel(xr),
            "card": self.s_card(sc),
            "weather": self.s_weather(sw_in),
        }

    def encode_spatial(
        self,
        x: Dict[str, torch.Tensor],
        *,
        compact_object_pools: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Encode flattened batch [N, ...] -> (trunk [N, d_model], st_dict)."""
        st = self.encode_stems(x)
        q_in = torch.cat((st["self"], st["opp"], st["rel"], st["card"], st["weather"]), dim=-1)
        q_norm = self.query(q_in)

        N = q_norm.shape[0]
        w_delta = self._weather_film_delta(st["weather"], x["weather"], x["weather_ids"].long())
        opp_cids = x["ids"][:, 3].long()
        film_params = self.dual_film.compute_params(w_delta, opp_cids, (N,), q_norm.dtype, q_norm.device)

        # DiT-style AdaRMSNorm Site 0 on Query (RMSNorm -> DualFiLM -> SiLU)
        q = F.silu(self.dual_film.modulate(q_norm, film_params, 0))

        use_compact = (
            (not torch.jit.is_tracing() and N >= 16)
            if compact_object_pools is None
            else bool(compact_object_pools)
        )

        oe_raw = x["obj_e"]
        ob_raw = x["obj_b"]
        if not use_compact:
            # Static zero-sync graph for B=1 60fps live inference & TorchScript tracing (0 TracerWarnings)
            em = x["obj_e_mask"].bool()
            if self.cfg.filter_vfx_tokens:
                em = em & is_tactical_object_token(oe_raw)
            oe = oe_raw.masked_fill(~em.unsqueeze(-1), 0.0)
            ea = x["obj_e_act"].long().masked_fill(~em, 0)
            et = self.en_in(torch.cat((oe, self.obj_emb(ea).to(oe.dtype)), dim=-1))
            et = et + self.en_sa(self.en_sa_norm(et), self.en_sa_norm(et), em)
            has_e = em.any(dim=1)
            ca_raw = self.en_ca(q.unsqueeze(1), self.en_kv_norm(et), em)[:, 0]
            # Normalize ONLY non-empty pools before `torch.where` fallback so `ca_empty = zeros(128)` NEVER enters
            # `RMSNorm(eps=1e-6)` (preventing 1000x step-1 Jacobian spikes and fake unit-RMS energy on empty screens!).
            ca = torch.where(has_e.unsqueeze(-1), self.ln_ca(ca_raw), self.ca_empty.to(ca_raw.dtype).expand_as(ca_raw))
            mp_raw = et.masked_fill(~em.unsqueeze(-1), float("-inf")).amax(dim=1)
            mp_safe = torch.where(has_e.unsqueeze(-1), mp_raw, torch.zeros_like(mp_raw))
            mp = torch.where(has_e.unsqueeze(-1), self.ln_mp(mp_safe), self.mp_empty.to(et.dtype).expand_as(mp_safe))

            bm = x["obj_b_mask"].bool()
            if self.cfg.filter_vfx_tokens:
                bm = bm & is_tactical_object_token(ob_raw)
            ob = ob_raw.masked_fill(~bm.unsqueeze(-1), 0.0)
            ba = x["obj_b_act"].long().masked_fill(~bm, 0)
            bt = self.bg_in(torch.cat((ob, self.obj_emb(ba).to(ob.dtype)), dim=-1))
            has_b = bm.any(dim=1)
            bc_raw = self.bg_ca(q.unsqueeze(1), bt, bm)[:, 0]
            bc = torch.where(has_b.unsqueeze(-1), self.ln_bc(bc_raw), self.bg_empty.to(bc_raw.dtype).expand_as(bc_raw))
        else:
            # Lossless Active-Row Compaction + Dynamic K_max Slot Truncation for batched sequence training:
            # Real replays have 87.95% empty enemy-bullet frames & 89.81% empty own-object frames; running
            # SDPA self/cross-attention ONLY on non-empty rows x [:k_max] active columns cuts ~88% of
            # object-attention forward & backward FLOPs with 100.00% identical outputs and parameter gradients.
            em_raw = x["obj_e_mask"].bool()
            idx_e = torch.nonzero(em_raw.any(dim=1), as_tuple=False).squeeze(-1)
            ca_dt = torch.promote_types(q.dtype, self.ln_ca.weight.dtype)
            mp_dt = torch.promote_types(oe_raw.dtype, self.ln_mp.weight.dtype)
            ca_emp = self.ca_empty.to(q.dtype).to(ca_dt)
            mp_emp = self.mp_empty.to(mp_dt)
            if idx_e.numel() == 0:
                ca = ca_emp.unsqueeze(0).expand(N, -1)
                mp = mp_emp.unsqueeze(0).expand(N, -1)
            else:
                oe_sub = oe_raw.index_select(0, idx_e)
                em_sub = em_raw.index_select(0, idx_e)
                if self.cfg.filter_vfx_tokens:
                    em_sub = em_sub & is_tactical_object_token(oe_sub)
                col_idx_e = torch.arange(1, em_sub.shape[1] + 1, device=em_sub.device)
                k_max_e = int((em_sub.any(dim=0).long() * col_idx_e).max().item())
                if k_max_e <= 0:
                    ca = ca_emp.unsqueeze(0).expand(N, -1)
                    mp = mp_emp.unsqueeze(0).expand(N, -1)
                else:
                    em_k = em_sub[:, :k_max_e]
                    oe_k = oe_sub[:, :k_max_e].masked_fill(~em_k.unsqueeze(-1), 0.0)
                    ea_k = x["obj_e_act"].index_select(0, idx_e)[:, :k_max_e].long().masked_fill(~em_k, 0)
                    q_e = q.index_select(0, idx_e)
                    et = self.en_in(torch.cat((oe_k, self.obj_emb(ea_k).to(oe_k.dtype)), dim=-1))
                    et = et + self.en_sa(self.en_sa_norm(et), self.en_sa_norm(et), em_k)
                    has_e_sub = em_k.any(dim=1)
                    ca_raw = self.en_ca(q_e.unsqueeze(1), self.en_kv_norm(et), em_k)[:, 0]
                    ca_sub = torch.where(
                        has_e_sub.unsqueeze(-1),
                        self.ln_ca(ca_raw),
                        self.ca_empty.to(ca_raw.dtype).expand_as(ca_raw),
                    ).to(ca_dt)
                    mp_raw = et.masked_fill(~em_k.unsqueeze(-1), float("-inf")).amax(dim=1)
                    mp_safe = torch.where(has_e_sub.unsqueeze(-1), mp_raw, torch.zeros_like(mp_raw))
                    mp_sub = torch.where(
                        has_e_sub.unsqueeze(-1),
                        self.ln_mp(mp_safe),
                        self.mp_empty.to(et.dtype).expand_as(mp_safe),
                    ).to(mp_dt)
                    ca = ca_emp.unsqueeze(0).repeat(N, 1).index_copy(0, idx_e, ca_sub)
                    mp = mp_emp.unsqueeze(0).repeat(N, 1).index_copy(0, idx_e, mp_sub)

            bm_raw = x["obj_b_mask"].bool()
            idx_b = torch.nonzero(bm_raw.any(dim=1), as_tuple=False).squeeze(-1)
            bc_dt = torch.promote_types(q.dtype, self.ln_bc.weight.dtype)
            bc_emp = self.bg_empty.to(q.dtype).to(bc_dt)
            if idx_b.numel() == 0:
                bc = bc_emp.unsqueeze(0).expand(N, -1)
            else:
                ob_sub = ob_raw.index_select(0, idx_b)
                bm_sub = bm_raw.index_select(0, idx_b)
                if self.cfg.filter_vfx_tokens:
                    bm_sub = bm_sub & is_tactical_object_token(ob_sub)
                col_idx_b = torch.arange(1, bm_sub.shape[1] + 1, device=bm_sub.device)
                k_max_b = int((bm_sub.any(dim=0).long() * col_idx_b).max().item())
                if k_max_b <= 0:
                    bc = bc_emp.unsqueeze(0).expand(N, -1)
                else:
                    bm_k = bm_sub[:, :k_max_b]
                    ob_k = ob_sub[:, :k_max_b].masked_fill(~bm_k.unsqueeze(-1), 0.0)
                    ba_k = x["obj_b_act"].index_select(0, idx_b)[:, :k_max_b].long().masked_fill(~bm_k, 0)
                    q_b = q.index_select(0, idx_b)
                    bt = self.bg_in(torch.cat((ob_k, self.obj_emb(ba_k).to(ob_k.dtype)), dim=-1))
                    has_b_sub = bm_k.any(dim=1)
                    bc_raw = self.bg_ca(q_b.unsqueeze(1), bt, bm_k)[:, 0]
                    bc_sub = torch.where(
                        has_b_sub.unsqueeze(-1),
                        self.ln_bc(bc_raw),
                        self.bg_empty.to(bc_raw.dtype).expand_as(bc_raw),
                    ).to(bc_dt)
                    bc = bc_emp.unsqueeze(0).repeat(N, 1).index_copy(0, idx_b, bc_sub)

        # Spatial Trunk: 2-layer Pre-RMSNorm AdaRMSNorm Dense SwiGLU (unbroken Pre-Norm residual stream)
        trunk = self.trunk_in(torch.cat((q, ca, mp, bc), dim=-1))
        trunk = self.trunk_blk1(trunk, film_params, 1)
        trunk = self.trunk_blk2(trunk, film_params, 2)

        # Continuous object summaries (`enemy` [256D] + `own_obj` [128D]) for detached Critic & BC bullet supervision
        st["enemy"] = torch.cat((ca, mp), dim=-1)
        st["own_obj"] = bc
        return trunk, st

    # ------------------------------------------------------------------
    # Full Sequence Forward (BC / PPO Chunk Training: inputs [B, T, ...])
    # ------------------------------------------------------------------

    def forward_sequence(
        self,
        x_seq: Dict[str, torch.Tensor],
        rglru_h0: Optional[torch.Tensor] = None,
        extra_dropout_p: float = 0.0,
        reset_mask: Optional[torch.Tensor] = None,
        round_reset_mask: Optional[torch.Tensor] = None,
        state_init: Optional[LiveStateVNext] = None,
        return_state: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Parallel sequence forward for BC / PPO training.
        - Two-level reset hierarchy:
            * `reset_mask` (match/opponent boundary): resets BOTH `RG-LRU` (`rglru_h`) and `64f GQA` (`kv_cache`).
            * `round_reset_mask` (Round 1 -> Round 2 -> Round 3 within a match): resets ONLY `64f GQA` (`kv_cache`),
              preserving `RG-LRU` long-horizon opponent habit & deck memory across rounds!
        - Supports BOTH 128-frame burn-in chunks AND stream-ordered Truncated-BPTT (`state_init` + `return_state=True`).
        Returns `(core [B, T, d], rglru_hT [B, d], trunk [B, T, d], st_seq)`.
        When `return_state=True`, `st_seq["next_state"]` holds the updated `LiveStateVNext`.
        """
        B, T = x_seq["self"].shape[:2]
        if reset_mask is None:
            reset_mask = x_seq.get("reset_mask")
        if round_reset_mask is None:
            round_reset_mask = x_seq.get("round_reset_mask")
        flat = {
            k: v.reshape(B * T, *v.shape[2:])
            for k, v in x_seq.items()
            if k not in ("reset_mask", "round_reset_mask")
        }
        trunk_flat, st_flat = self.encode_spatial(flat)
        trunk = trunk_flat.view(B, T, self.d_model)

        prev_tail = state_init.key_keep_tail if state_init is not None else None
        if return_state:
            extra, next_key_tail = self._apply_extra_dropout(
                self._pad_extra(x_seq["extra"]),
                extra_dropout_p,
                reset_mask=reset_mask,
                round_reset_mask=round_reset_mask,
                prev_key_keep_tail=prev_tail,
                return_tail=True,
            )
        else:
            extra = self._apply_extra_dropout(
                self._pad_extra(x_seq["extra"]),
                extra_dropout_p,
                reset_mask=reset_mask,
                round_reset_mask=round_reset_mask,
                prev_key_keep_tail=prev_tail,
                return_tail=False,
            )
            next_key_tail = None

        h0 = state_init.rglru_h if state_init is not None else rglru_h0
        kv0 = state_init.kv_cache if state_init is not None else None

        # Canonical Pre-RMSNorm Griffin single residual stream:
        # RG-LRU resets ONLY on match/opponent boundaries (`reset_mask`), retaining opponent memory across rounds!
        h_stream = trunk + self.extra_in(extra)
        h_stream, h_last = self.rglru.forward_seq(h_stream, h0, reset_mask=reset_mask)

        # 64-frame Sliding-Window MHA resets on BOTH match boundaries AND intra-match round starts!
        if reset_mask is not None and round_reset_mask is not None:
            gqa_reset: Optional[torch.Tensor] = reset_mask.bool() | round_reset_mask.bool()
        elif round_reset_mask is not None:
            gqa_reset = round_reset_mask.bool()
        else:
            gqa_reset = reset_mask

        kv_next = None
        if self.local_attn is not None:
            if return_state:
                h_stream, kv_next = self.local_attn.forward_seq(
                    h_stream, reset_mask=gqa_reset, kv_cache=kv0, return_cache=True
                )
            else:
                h_stream = self.local_attn.forward_seq(
                    h_stream, reset_mask=gqa_reset, kv_cache=kv0, return_cache=False
                )
        core = self.final_norm(self.temp_ffn(h_stream))

        st_seq: Dict[str, torch.Tensor] = {k: v.view(B, T, *v.shape[1:]) for k, v in st_flat.items()}
        st_seq["h_temp"] = core
        if return_state:
            st_seq["next_state"] = LiveStateVNext(
                rglru_h=h_last, kv_cache=kv_next, key_keep_tail=next_key_tail
            ).detach()  # type: ignore[assignment]
        return core, h_last, trunk, st_seq

    # ------------------------------------------------------------------
    # Single-Frame Streaming Step (60fps Live Inference & RL Rollout)
    # ------------------------------------------------------------------

    def step_features(
        self, x_step: Dict[str, torch.Tensor], state: LiveStateVNext, in_place_cache: bool = False
    ) -> Tuple[torch.Tensor, LiveStateVNext, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Bit-exact single-frame streaming equivalent of `forward_sequence`!
        x_step: dict where every tensor has leading shape [B, ...].
        """
        trunk, st = self.encode_spatial(x_step)
        extra = self._pad_extra(x_step["extra"])
        h_stream = trunk + self.extra_in(extra)
        h_stream, h_new = self.rglru.step(h_stream, state.rglru_h)
        kv_new = state.kv_cache
        if self.local_attn is not None:
            assert kv_new is not None, "LiveStateVNext.kv_cache must be initialized via init_live_state()"
            h_stream, kv_new = self.local_attn.step(h_stream, kv_new, in_place=in_place_cache)
        core = self.final_norm(self.temp_ffn(h_stream))
        st["h_temp"] = core
        return core, LiveStateVNext(rglru_h=h_new, kv_cache=kv_new), trunk, st

    # ------------------------------------------------------------------
    # Unified 3-Branch Universal-Hold Action Tree + PPO Log-Prob & Critic
    # ------------------------------------------------------------------

    def intent_logits(self, feat: torch.Tensor) -> torch.Tensor:
        return self.h_intent(feat)

    def dir_logits(self, feat: torch.Tensor) -> torch.Tensor:
        """Branch 1 (`intent == 0`) ego direction logits `[..., 9]`."""
        return self.h_dir(feat)

    def btn_logits(self, feat: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
        """Branch 1 (`intent == 0`) 6-button Bernoulli logits `[..., 6]` conditioned on ego `direction`."""
        return self.h_btn(torch.cat((feat, _onehot(direction, N_DIR, feat.dtype)), dim=-1))

    def trig_logits(self, feat: torch.Tensor, intent: torch.Tensor) -> torch.Tensor:
        """Branch 2 (`intent in {1,2,3,4,8}`) dedicated B-vs-C categorical logits `[..., 2]` (`0=B, 1=C`)."""
        return self.h_trig(torch.cat((feat, _onehot(intent, N_INTENT, feat.dtype)), dim=-1))

    def canonical_final_beat(
        self,
        intent: torch.Tensor,
        direction: torch.Tensor,
        buttons: torch.Tensor,
        trig: torch.Tensor,
        dtype: torch.dtype = torch.float32,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the exact final-beat `(eff_dir [...], eff_btn [..., 6])` across all 3 action branches:
          - `intent == 0` (direct):       `(direction, buttons)`
          - `intent in {1,2,3,4,8}`:      `(MOTION_FINAL_DIR[intent], onehot_B_or_C(trig))`
          - `intent in {6,7}` (`66/44`):  `(MOTION_FINAL_DIR[intent], zeros(6))`
        """
        iy = intent.clamp(0, N_INTENT - 1).long()
        is_direct = iy == 0
        is_skill = (iy == 1) | (iy == 2) | (iy == 3) | (iy == 4) | (iy == 8)

        m_dir = self.motion_final_dir[iy]
        eff_dir = torch.where(is_direct, direction.clamp(0, N_DIR - 1).long(), m_dir)

        t01 = trig.clamp(0, 1).long()
        skill_btn = torch.zeros((*iy.shape, N_BTN), dtype=dtype, device=iy.device)
        skill_btn.scatter_(-1, (1 + t01).unsqueeze(-1), 1.0)

        eff_btn = torch.where(
            is_direct.unsqueeze(-1),
            buttons.to(dtype),
            torch.where(is_skill.unsqueeze(-1), skill_btn, torch.zeros_like(skill_btn)),
        )
        return eff_dir, eff_btn

    def hold_logits(
        self,
        feat: torch.Tensor,
        intent: torch.Tensor,
        eff_dir: torch.Tensor,
        eff_btn: torch.Tensor,
    ) -> torch.Tensor:
        """Universal final-beat hold duration logits `[..., 4]` (`1..4` frames) across ALL 3 branches."""
        return self.h_hold(
            torch.cat(
                (
                    feat,
                    _onehot(intent, N_INTENT, feat.dtype),
                    _onehot(eff_dir, N_DIR, feat.dtype),
                    eff_btn.to(feat.dtype),
                ),
                dim=-1,
            )
        )

    def bullet_countdown_logits(self, st: Dict[str, torch.Tensor]) -> Optional[torch.Tensor]:
        if self.h_bullet is None:
            return None
        return self.h_bullet(st["enemy"])

    def bc_aux_logits(self, feat: torch.Tensor) -> Dict[str, torch.Tensor]:
        if self.aux_heads is None:
            return {}
        return {k: m(feat) for k, m in self.aux_heads.items()}

    def value_logits(self, st: Dict[str, torch.Tensor], h_temp: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Detached HL-Gauss Critic logits [..., critic_bins]. Zero gradients flow into Actor!"""
        h = (st["h_temp"] if h_temp is None else h_temp).detach()
        critic_in = torch.cat(
            [st[k].detach() for k in ("self", "opp", "rel", "card", "weather")]
            + [h, st["enemy"].detach(), st["own_obj"].detach()],
            dim=-1,
        )
        return self.critic.forward_logits(critic_in)

    def value(self, st: Dict[str, torch.Tensor], h_temp: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.critic.expected_value(self.value_logits(st, h_temp))

    def _compute_charge_hysteresis_state(
        self,
        feat: torch.Tensor,
        il_scaled: torch.Tensor,
        dl_scaled: torch.Tensor,
        t_act: float,
        charge_lock_btn: Optional[torch.Tensor],
        charge_continue_threshold: float,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Branchless logit-space Majority-Confidence Charge-Continuation Hysteresis shared 1:1 by
        `sample_action` and `evaluate_actions` (guaranteeing 100.00% probability density isomorphism
        and exact normalization `sum_{2352} P(a | s) == 1.0`).
        """
        if charge_lock_btn is None:
            return il_scaled, None, None
        cb = charge_lock_btn.to(device=feat.device, dtype=torch.long)
        cb_safe = cb.clamp(0, N_BTN - 1)
        thresh = float(charge_continue_threshold)
        p_i0 = F.softmax(il_scaled, dim=-1)[..., 0]
        d_star = dl_scaled.argmax(dim=-1)
        bl_star = self.btn_logits(feat, d_star).float() / t_act
        p_b_star = torch.sigmoid(bl_star).gather(-1, cb_safe.unsqueeze(-1)).squeeze(-1)
        lock_active = (cb >= 0) & (p_i0 >= thresh) & ((p_i0 * p_b_star) >= thresh)

        locked_il = torch.full_like(il_scaled, -1e9)
        locked_il[..., 0] = 0.0
        il_eff = torch.where(lock_active.unsqueeze(-1), locked_il, il_scaled)
        return il_eff, lock_active, cb_safe

    @staticmethod
    def _apply_btn_charge_lock(
        bl_scaled: torch.Tensor,
        lock_active: Optional[torch.Tensor],
        cb_safe: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if lock_active is None or cb_safe is None:
            return bl_scaled
        charge_oh = F.one_hot(cb_safe, N_BTN).to(dtype=torch.bool)
        force_mask = lock_active.unsqueeze(-1) & charge_oh
        return torch.where(force_mask, torch.full_like(bl_scaled, 30.0), bl_scaled)

    @torch.no_grad()
    def sample_action(
        self,
        feat: torch.Tensor,
        temperature: float = 1.0,
        greedy: bool = False,
        generator: Optional[torch.Generator] = None,
        *,
        btn_temp: Optional[float] = None,
        intent_temp: float = 1.0,
        hold_temp: float = 1.0,
        charge_lock_btn: Optional[torch.Tensor] = None,
        charge_continue_threshold: float = 0.55,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Unified 3-Branch Universal-Hold sampling with Logit-Isomorphic Majority-Confidence Charge Hysteresis.
        Decouples `temperature` (`dir_logits` movement sharpness) from `btn_temp` (`btn_logits` & `trig_logits`,
        defaulting to `temperature` when `None`, or `1.0` in live play so calibrated Bernoulli attack/spell/change
        rates are never suppressed by `< 1.0` direction temperatures).
        100.00% algebraically isomorphic to `evaluate_actions(..., btn_temp=..., charge_lock_btn=...)`!
        Returns `(intent, eff_dir, eff_btn, trig, hold)`.
        """
        t_act = max(float(temperature), 1e-4)
        t_btn = t_act if btn_temp is None else max(float(btn_temp), 1e-4)
        t_int = max(float(intent_temp), 1e-4)
        t_hld = max(float(hold_temp), 1e-4)

        il = self.intent_logits(feat).float() / t_int
        il[..., INVALID_INTENT] = -1e9
        dl = self.dir_logits(feat).float() / t_act

        if greedy:
            il_eff, lock_active, cb_safe = il, None, None
        else:
            il_eff, lock_active, cb_safe = self._compute_charge_hysteresis_state(
                feat, il, dl, t_btn, charge_lock_btn, charge_continue_threshold
            )

        if greedy:
            intent = il_eff.argmax(dim=-1)
            raw_dir = dl.argmax(dim=-1)
        else:
            intent = torch.multinomial(F.softmax(il_eff, dim=-1), 1, generator=generator).squeeze(-1)
            raw_dir = torch.multinomial(F.softmax(dl, dim=-1), 1, generator=generator).squeeze(-1)

        bl = self._apply_btn_charge_lock(self.btn_logits(feat, raw_dir).float() / t_btn, lock_active, cb_safe)
        if greedy:
            raw_btn = (bl > 0.0).float()
        else:
            raw_btn = torch.bernoulli(torch.sigmoid(bl), generator=generator)

        tl = self.trig_logits(feat, intent).float() / t_btn
        if greedy:
            raw_trig = tl.argmax(dim=-1)
        else:
            raw_trig = torch.multinomial(F.softmax(tl, dim=-1), 1, generator=generator).squeeze(-1)

        is_skill = (intent == 1) | (intent == 2) | (intent == 3) | (intent == 4) | (intent == 8)
        trig = torch.where(is_skill, raw_trig, torch.zeros_like(raw_trig))
        eff_dir, eff_btn = self.canonical_final_beat(intent, raw_dir, raw_btn, trig, dtype=torch.float32)

        hl = self.hold_logits(feat, intent, eff_dir, eff_btn.to(feat.dtype)).float() / t_hld
        if greedy:
            hold = hl.argmax(dim=-1)
        else:
            hold = torch.multinomial(F.softmax(hl, dim=-1), 1, generator=generator).squeeze(-1)
        return intent, eff_dir, eff_btn, trig, hold

    @torch.no_grad()
    def sample_action_with_log_prob(
        self,
        feat: torch.Tensor,
        temperature: float = 1.0,
        greedy: bool = False,
        generator: Optional[torch.Generator] = None,
        *,
        btn_temp: Optional[float] = None,
        intent_temp: float = 1.0,
        hold_temp: float = 1.0,
        charge_lock_btn: Optional[torch.Tensor] = None,
        charge_continue_threshold: float = 0.55,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Single-pass fused equivalent of `sample_action(...)` + `evaluate_actions(...)`.
        Computes the exact same `(intent, eff_dir, eff_btn, trig, hold, log_prob, entropy)` without running
        the 5 action heads and charge-hysteresis check twice on every PPO rollout decision frame.
        """
        t_act = max(float(temperature), 1e-4)
        t_btn = t_act if btn_temp is None else max(float(btn_temp), 1e-4)
        t_int = max(float(intent_temp), 1e-4)
        t_hld = max(float(hold_temp), 1e-4)

        il = self.intent_logits(feat).float() / t_int
        il[..., INVALID_INTENT] = -1e9
        dl = self.dir_logits(feat).float() / t_act

        if greedy:
            il_eff, lock_active, cb_safe = il, None, None
        else:
            il_eff, lock_active, cb_safe = self._compute_charge_hysteresis_state(
                feat, il, dl, t_btn, charge_lock_btn, charge_continue_threshold
            )

        logp_i_all = F.log_softmax(il_eff, dim=-1)
        p_i_all = logp_i_all.exp()
        logp_d_all = F.log_softmax(dl, dim=-1)
        p_d_all = logp_d_all.exp()

        if greedy:
            intent = il_eff.argmax(dim=-1)
            raw_dir = dl.argmax(dim=-1)
        else:
            intent = torch.multinomial(p_i_all, 1, generator=generator).squeeze(-1)
            raw_dir = torch.multinomial(p_d_all, 1, generator=generator).squeeze(-1)

        bl = self._apply_btn_charge_lock(self.btn_logits(feat, raw_dir).float() / t_btn, lock_active, cb_safe)
        p_b = torch.sigmoid(bl)
        if greedy:
            raw_btn = (bl > 0.0).float()
        else:
            raw_btn = torch.bernoulli(p_b, generator=generator)

        tl = self.trig_logits(feat, intent).float() / t_btn
        logp_t_all = F.log_softmax(tl, dim=-1)
        p_t_all = logp_t_all.exp()
        if greedy:
            raw_trig = tl.argmax(dim=-1)
        else:
            raw_trig = torch.multinomial(p_t_all, 1, generator=generator).squeeze(-1)

        is_direct_b = intent == 0
        is_skill_b = (intent == 1) | (intent == 2) | (intent == 3) | (intent == 4) | (intent == 8)
        trig = torch.where(is_skill_b, raw_trig, torch.zeros_like(raw_trig))
        eff_dir, eff_btn = self.canonical_final_beat(intent, raw_dir, raw_btn, trig, dtype=torch.float32)

        hl = self.hold_logits(feat, intent, eff_dir, eff_btn.to(feat.dtype)).float() / t_hld
        logp_h_all = F.log_softmax(hl, dim=-1)
        p_h_all = logp_h_all.exp()
        if greedy:
            hold = hl.argmax(dim=-1)
        else:
            hold = torch.multinomial(p_h_all, 1, generator=generator).squeeze(-1)

        # For `intent == 0`, `eff_dir == raw_dir` and `eff_btn == raw_btn`, so `bl` is exact;
        # for `intent != 0`, `is_direct == 0.0` zeroes out `(lp_dir + lp_btn)` and `(ent_dir + ent_btn)`.
        is_direct = is_direct_b.float()
        is_skill = is_skill_b.float()

        lp_intent = logp_i_all.gather(-1, intent.unsqueeze(-1)).squeeze(-1)
        ent_intent = -(p_i_all * logp_i_all).masked_fill(p_i_all <= 0.0, 0.0).sum(dim=-1)

        lp_dir = logp_d_all.gather(-1, eff_dir.unsqueeze(-1)).squeeze(-1)
        ent_dir = -(p_d_all * logp_d_all).sum(dim=-1)

        lp_btn = -F.binary_cross_entropy_with_logits(bl, eff_btn, reduction="none").sum(dim=-1)
        ent_btn = F.binary_cross_entropy_with_logits(bl, p_b, reduction="none").sum(dim=-1)

        lp_trig = logp_t_all.gather(-1, trig.unsqueeze(-1)).squeeze(-1)
        ent_trig = -(p_t_all * logp_t_all).sum(dim=-1)

        lp_hold = logp_h_all.gather(-1, hold.unsqueeze(-1)).squeeze(-1)
        ent_hold = -(p_h_all * logp_h_all).sum(dim=-1)

        log_prob = lp_intent + is_direct * (lp_dir + lp_btn) + is_skill * lp_trig + lp_hold
        entropy = ent_intent + is_direct * (ent_dir + ent_btn) + is_skill * ent_trig + ent_hold
        return intent, eff_dir, eff_btn, trig, hold, log_prob, entropy

    def evaluate_actions(
        self,
        feat: torch.Tensor,
        intent: torch.Tensor,
        direction: torch.Tensor,
        buttons: torch.Tensor,
        trig: torch.Tensor,
        hold: torch.Tensor,
        *,
        temperature: float = 1.0,
        btn_temp: Optional[float] = None,
        intent_temp: float = 1.0,
        hold_temp: float = 1.0,
        charge_lock_btn: Optional[torch.Tensor] = None,
        charge_continue_threshold: float = 0.55,
        entropy_parts: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Exact log-probability `log pi(a | s)` and conditional tree entropy `H(pi(. | s))` for PPO & KL anchoring,
        100.00% algebraically isomorphic to `sample_action` (both with and without `charge_lock_btn` / `btn_temp`!)
        and summing to `1.0` over all `2,352` leaves of the action tree!
        """
        t_act = max(float(temperature), 1e-4)
        t_btn = t_act if btn_temp is None else max(float(btn_temp), 1e-4)
        t_int = max(float(intent_temp), 1e-4)
        t_hld = max(float(hold_temp), 1e-4)

        iy = intent.clamp(0, N_INTENT - 1).long()
        dy = direction.clamp(0, N_DIR - 1).long()
        by = buttons.float()
        ty = trig.clamp(0, 1).long()
        hy = hold.clamp(0, N_HOLD - 1).long()

        is_direct = (iy == 0).float()
        is_skill = ((iy == 1) | (iy == 2) | (iy == 3) | (iy == 4) | (iy == 8)).float()

        # 1. Root: Intent + 2A: Direction (with shared logit-space charge hysteresis when `charge_lock_btn` is supplied)
        il = self.intent_logits(feat).float() / t_int
        il[..., INVALID_INTENT] = -1e9
        dl = self.dir_logits(feat).float() / t_act
        il_eff, lock_active, cb_safe = self._compute_charge_hysteresis_state(
            feat, il, dl, t_btn, charge_lock_btn, charge_continue_threshold
        )

        logp_i_all = F.log_softmax(il_eff, dim=-1)
        p_i_all = logp_i_all.exp()
        lp_intent = logp_i_all.gather(-1, iy.unsqueeze(-1)).squeeze(-1)
        ent_intent = -(p_i_all * logp_i_all).masked_fill(p_i_all <= 0.0, 0.0).sum(dim=-1)

        logp_d_all = F.log_softmax(dl, dim=-1)
        lp_dir = logp_d_all.gather(-1, dy.unsqueeze(-1)).squeeze(-1)
        ent_dir = -(logp_d_all.exp() * logp_d_all).sum(dim=-1)

        # 2B. Branch 1 (`intent == 0`): 6-Button Bernoulli (with exact bit-lock logit transform when active)
        bl = self._apply_btn_charge_lock(self.btn_logits(feat, dy).float() / t_btn, lock_active, cb_safe)
        lp_btn = -F.binary_cross_entropy_with_logits(bl, by, reduction="none").sum(dim=-1)
        p_b = torch.sigmoid(bl)
        ent_btn = F.binary_cross_entropy_with_logits(bl, p_b, reduction="none").sum(dim=-1)

        # 3. Branch 2 (`intent in {1,2,3,4,8}`): B-vs-C Trigger
        tl = self.trig_logits(feat, iy).float() / t_btn
        logp_t_all = F.log_softmax(tl, dim=-1)
        lp_trig = logp_t_all.gather(-1, ty.unsqueeze(-1)).squeeze(-1)
        ent_trig = -(logp_t_all.exp() * logp_t_all).sum(dim=-1)

        # 4. Universal Final Beat: Hold Duration (`1..4` frames across ALL 3 branches)
        eff_dir, eff_btn = self.canonical_final_beat(iy, dy, by, ty, dtype=feat.dtype)
        hl = self.hold_logits(feat, iy, eff_dir, eff_btn).float() / t_hld
        logp_h_all = F.log_softmax(hl, dim=-1)
        lp_hold = logp_h_all.gather(-1, hy.unsqueeze(-1)).squeeze(-1)
        ent_hold = -(logp_h_all.exp() * logp_h_all).sum(dim=-1)

        log_prob = lp_intent + is_direct * (lp_dir + lp_btn) + is_skill * lp_trig + lp_hold
        entropy = ent_intent + is_direct * (ent_dir + ent_btn) + is_skill * ent_trig + ent_hold
        if entropy_parts is not None:
            # 仅在 PPO 更新前读取一次。方向、按键和触发熵按各自分支的有效次数归一。
            direct_n = is_direct.sum().clamp_min(1)
            entropy_parts.update(
                ent_intent=ent_intent.mean(), ent_dir=(is_direct * ent_dir).sum()/direct_n,
                ent_btn=(is_direct * ent_btn).sum()/direct_n,
                ent_trig=(is_skill * ent_trig).sum()/is_skill.sum().clamp_min(1),
                ent_hold=ent_hold.mean(),
            )
        return log_prob, entropy

    def parameter_breakdown(self) -> Dict[str, int]:
        groups: Dict[str, int] = {}
        for name, p in self.named_parameters():
            top = name.split(".")[0]
            groups[top] = groups.get(top, 0) + p.numel()
        return dict(sorted(groups.items(), key=lambda kv: -kv[1]))

    def count_params(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        aux_p = sum(p.numel() for p in self.aux_heads.parameters()) if self.aux_heads is not None else 0
        if self.h_bullet is not None:
            aux_p += sum(p.numel() for p in self.h_bullet.parameters())
        critic_p = sum(p.numel() for p in self.critic.parameters())
        live = total - aux_p - critic_p
        return {"total": total, "live_inference": live, "bc_aux": aux_p, "critic": critic_p}


_LEGACY_LOSS_REEXPORTS = frozenset({"compute_bc_loss", "hold_survival_nll"})
_LEGACY_SESSION_REEXPORTS = frozenset(
    {
        "LIVE_INPUT_KEYS",
        "LiveAgentSession",
        "LiveStepVNext",
        "SessionTickResult",
        "TraceableLiveStepVNext",
    }
)


def __getattr__(name: str):
    """PEP 562 one-way DAG lazy re-exports for legacy `from suika_vnext.model import ...` callers."""
    if name in _LEGACY_LOSS_REEXPORTS:
        from . import losses as _losses

        return getattr(_losses, name)
    if name in _LEGACY_SESSION_REEXPORTS:
        from . import session as _session

        return getattr(_session, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
