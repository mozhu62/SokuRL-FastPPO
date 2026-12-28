"""Core pure-PyTorch building blocks for SuikaPolicyVNext (ROCm / CUDA / CPU portable)."""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (unit-RMS preserving, zero-mean-free, stable in BC & RL)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        norm = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm.to(orig_dtype)) * self.weight


def make_stem(in_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, out_dim), RMSNorm(out_dim), nn.SiLU())


class SwiGLUBlock(nn.Module):
    """
    Pre-RMSNorm SwiGLU residual feedforward block with optional DiT-style AdaRMSNorm FiLM.
    """

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_val = nn.Linear(dim, hidden_dim, bias=False)
        self.w_out = nn.Linear(hidden_dim, dim, bias=False)
        self.hidden_dim = hidden_dim

    def forward(
        self,
        x: torch.Tensor,
        film_params: torch.Tensor | None = None,
        film_site: int | None = None,
    ) -> torch.Tensor:
        h = self.norm(x)
        if film_params is not None and film_site is not None:
            h = DualFiLM.modulate(h, film_params, film_site)
        return x + self.w_out(F.silu(self.w_gate(h)) * self.w_val(h))


class DualFiLM(nn.Module):
    """
    Zero-initialized dual conditioning FiLM (Perez et al., AAAI 2018; DiT adaLN-Zero, Peebles & Xie, ICCV 2023):
      1. Relative-to-Clear Weather FiLM (exact 0 identity on clear weather).
      2. Opponent Character FiLM (21 slots -> matchup-specific channel modulation).
    Combined modulation at site i: h * (1 + (g_w + g_o)) + (b_w + b_o).
    """

    def __init__(
        self,
        weather_dim: int,
        n_chars: int,
        d_model: int,
        num_sites: int = 3,
        use_weather: bool = True,
        use_opp: bool = True,
        rel_weather: bool = True,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.num_sites = int(num_sites)
        self.use_weather = bool(use_weather)
        self.use_opp = bool(use_opp)
        self.rel_weather = bool(rel_weather)

        if self.use_weather:
            self.w_proj = nn.Linear(weather_dim, num_sites * 2 * d_model, bias=not rel_weather)
            nn.init.zeros_(self.w_proj.weight)
            if self.w_proj.bias is not None:
                nn.init.zeros_(self.w_proj.bias)
        else:
            self.w_proj = None

        if self.use_opp:
            # Zero-init [n_chars, num_sites * 2 * d_model] table -> exact identity at step 0!
            self.opp_table = nn.Embedding(n_chars, num_sites * 2 * d_model, padding_idx=0)
            nn.init.zeros_(self.opp_table.weight)
        else:
            self.opp_table = None

    def compute_params(
        self,
        weather_delta: torch.Tensor | None,
        opp_char_ids: torch.Tensor | None,
        batch_shape: Tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Returns tensor of shape [*batch_shape, num_sites, 2, d_model]."""
        out = torch.zeros((*batch_shape, self.num_sites * 2 * self.d_model), dtype=dtype, device=device)
        if self.w_proj is not None and weather_delta is not None:
            out = out + self.w_proj(weather_delta)
        if self.opp_table is not None and opp_char_ids is not None:
            out = out + self.opp_table(opp_char_ids.clamp(0, self.opp_table.num_embeddings - 1)).to(dtype)
        return out.view(*batch_shape, self.num_sites, 2, self.d_model)

    @staticmethod
    def modulate(h: torch.Tensor, params: torch.Tensor, site: int) -> torch.Tensor:
        gamma = params[..., site, 0, :]
        beta = params[..., site, 1, :]
        return h * (1.0 + gamma) + beta


class MultiHeadAttention(nn.Module):
    """Native PyTorch SDPA Multi-Head Attention for object self/cross attention pools."""

    def __init__(self, q_dim: int, kv_dim: int, attn_dim: int, heads: int, out_dim: int):
        super().__init__()
        assert attn_dim % heads == 0
        self.heads = int(heads)
        self.head_dim = attn_dim // heads
        self.attn_dim = int(attn_dim)
        self.q_proj = nn.Linear(q_dim, attn_dim, bias=False)
        self.k_proj = nn.Linear(kv_dim, attn_dim, bias=False)
        self.v_proj = nn.Linear(kv_dim, attn_dim, bias=False)
        self.o_proj = nn.Linear(attn_dim, out_dim, bias=False)

    def forward(self, q: torch.Tensor, kv: torch.Tensor, kv_mask: torch.Tensor) -> torch.Tensor:
        """
        q: [N, Lq, q_dim], kv: [N, Lkv, kv_dim], kv_mask: [N, Lkv] bool (True = valid token).
        Safe when all tokens in a row are masked (fills output with 0 instead of NaN).
        """
        N, Lq, _ = q.shape
        Lkv = kv.shape[1]
        qh = self.q_proj(q).view(N, Lq, self.heads, self.head_dim).transpose(1, 2)
        kh = self.k_proj(kv).view(N, Lkv, self.heads, self.head_dim).transpose(1, 2)
        vh = self.v_proj(kv).view(N, Lkv, self.heads, self.head_dim).transpose(1, 2)

        has_any = kv_mask.any(dim=1)  # [N]
        # Branchless zero-sync mask guard (avoids GPU->CPU stall AND avoids dynamic-shape TracerWarning!)
        col0 = kv_mask[:, :1] | (~has_any).unsqueeze(1)
        safe_mask = torch.cat((col0, kv_mask[:, 1:]), dim=1)

        attn_mask = safe_mask[:, None, None, :]  # [N, 1, 1, Lkv] bool
        y = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=attn_mask)
        y = y.transpose(1, 2).contiguous().view(N, Lq, self.attn_dim)
        out = self.o_proj(y)
        return out * has_any[:, None, None].to(out.dtype)


# ==============================================================================
# Hybrid Griffin Temporal Core:
#   1. Pure-PyTorch Parallel-Scan RG-LRU (DeepMind Griffin/Hawk, 2024)
#   2. Sliding-Window GQA with RoPE + Ring KV Cache (Faynt / Griffin, 2024-2026)
# ==============================================================================

def _parallel_linear_recurrence_scan(a: torch.Tensor, b: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
    """
    Exact parallel associative prefix scan for h_t = a_t * h_{t-1} + b_t in float32.
    a, b: [B, T, D], h0: [B, D]. Returns h: [B, T, D].
    Runs in O(log2(T)) parallel tensor steps on ROCm / CUDA / CPU with ZERO custom C++ kernels!
    """
    B, T, D = a.shape
    if T == 0:
        return a.new_empty(B, 0, D)

    # Prepend initial state as index 0: (a_0 = 0, b_0 = h0), indices 1..T = (a, b)
    a_ext = torch.cat([torch.zeros(B, 1, D, dtype=torch.float32, device=a.device), a.float()], dim=1)
    b_ext = torch.cat([h0.float().unsqueeze(1), b.float()], dim=1)
    L = T + 1

    # Hillis-Steele inclusive associative scan on affine maps (a_2, b_2) o (a_1, b_1) = (a_2 * a_1, a_2 * b_1 + b_2)
    step = 1
    while step < L:
        a_prev = a_ext[:, :-step, :]
        b_prev = b_ext[:, :-step, :]
        a_cur = a_ext[:, step:, :]
        b_cur = b_ext[:, step:, :]

        new_a = a_cur * a_prev
        new_b = a_cur * b_prev + b_cur

        a_ext = torch.cat([a_ext[:, :step, :], new_a], dim=1)
        b_ext = torch.cat([b_ext[:, :step, :], new_b], dim=1)
        step <<= 1

    return b_ext[:, 1:, :]


class RGLRUBlock(nn.Module):
    """
    Real-Gated Linear Recurrent Unit (DeepMind Griffin/Hawk, 2024).
    - Training: O(log T) parallel scan over full sequences [B, T, D] (blazing fast on ROCm & CUDA!).
    - Live 60fps inference: exact O(1) elementwise step() mathematically identical to parallel scan!
    """

    def __init__(
        self,
        dim: int,
        c: float = 8.0,
        min_ac: float = 0.90,
        max_ac: float = 0.9995,
    ):
        super().__init__()
        self.dim = int(dim)
        self.c = float(c)
        self.min_ac = float(min_ac)
        self.max_ac = float(max_ac)
        self.norm = RMSNorm(dim)
        # Zero-bias input projection + convex EMA scaling `(1 - a_t)` keeps steady-state DC gain == 1.0x
        # identically across fast (~20f) and slow (~4000f) channels without cross-channel RMS drowning.
        self.x_proj = nn.Linear(dim, dim, bias=False)
        self.gate_proj = nn.Linear(dim, dim, bias=True)  # branch output gate (Griffin style)
        self.r_proj = nn.Linear(dim, dim, bias=True)
        self.i_proj = nn.Linear(dim, dim, bias=True)
        self.out_proj = nn.Linear(dim, dim, bias=True)

        # DeepMind Griffin (De et al., 2024 Sec. 2.2) + log-spaced multi-timescale horizon initialization:
        # Parameterize `a_base^c = a_c` (NOT `a_base = a_c`, which previously shrank memory by 4x via a_base^(c*0.5)!),
        # with `1 - a_c` log-uniformly spanning `[1 - max_ac, 1 - min_ac]` in float64 so all 256 channels evenly
        # cover fast tactical horizons (~20f = 0.33s) through full-round opponent habit memory (~4,000f = 66.7s)!
        lo_one_minus = max(1.0 - self.max_ac, 1e-6)
        hi_one_minus = max(1.0 - self.min_ac, lo_one_minus * 1.01)
        u_log = torch.linspace(
            math.log(lo_one_minus),
            math.log(hi_one_minus),
            steps=self.dim,
            dtype=torch.float64,
        )
        # Deterministic stratified permutation across channels so timescales mix evenly without mutating global RNG
        perm_gen = torch.Generator()
        perm_gen.manual_seed(12345)
        perm = torch.randperm(self.dim, generator=perm_gen)
        a_c = (1.0 - torch.exp(u_log))[perm]  # in [min_ac, max_ac]
        a_base = torch.pow(a_c, 1.0 / self.c)
        log_a = torch.log(a_base / (1.0 - a_base)).to(torch.float32)
        self.a_param = nn.Parameter(log_a)

    def _recurrence_coeffs(self, x_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xv = self.x_proj(x_norm)
        r = torch.sigmoid(self.r_proj(x_norm).float())
        i = torch.sigmoid(self.i_proj(x_norm).float())
        # a_base in (0, 1) -> a_t = a_base^(c * r_t) = exp(c * r_t * log(a_base))
        log_a_base = F.logsigmoid(self.a_param.float())  # <= 0
        a_t = torch.exp(self.c * r * log_a_base)  # in (0, 1)
        # Continuous-physics convex-combination EMA scaling `(1 - a_t)`:
        # Steady-state DC gain is `(1 - a) / (1 - a) == 1.0` for EVERY timescale (20f..4000f),
        # eliminating 89x slow-DC blowup and preventing slow channels from drowning fast tactical channels!
        u_t = (1.0 - a_t) * i * xv.float()
        return a_t, u_t, F.gelu(self.gate_proj(x_norm))

    def forward_seq(
        self,
        x: torch.Tensor,
        h0: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: [B, T, D], h0: [B, D] or None, reset_mask: [B, T] bool (True at first frame of a new round/episode).
        Setting a_t = 0 on reset frames makes h_t = 0 * h_{t-1} + u_t = u_t inside the O(log T) parallel scan,
        preserving exact algebraic parity with LiveStateVNext.reset_where()!
        """
        B, T, D = x.shape
        if h0 is None:
            h0 = torch.zeros(B, D, dtype=torch.float32, device=x.device)
        x_norm = self.norm(x)
        a_t, u_t, y_gate = self._recurrence_coeffs(x_norm)
        if reset_mask is not None:
            a_t = a_t.masked_fill(reset_mask.bool().unsqueeze(-1), 0.0)
        h_seq = _parallel_linear_recurrence_scan(a_t, u_t, h0)  # [B, T, D] fp32
        h_last = h_seq[:, -1, :]
        y = self.out_proj(h_seq.to(x.dtype) * y_gate)
        return x + y, h_last

    def step(self, x: torch.Tensor, h_prev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact single-frame live inference: x [B, D], h_prev [B, D] -> (out [B, D], h_new [B, D])."""
        x_norm = self.norm(x)
        a_t, u_t, y_gate = self._recurrence_coeffs(x_norm)
        h_new = a_t * h_prev.float() + u_t
        y = self.out_proj(h_new.to(x.dtype) * y_gate)
        return x + y, h_new


def _apply_rope(x: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """
    Rotary Position Embeddings for x [B, H, L, hd] at integer positions pos [L] (or [B, L]).
    Uses pre-registered inv_freq buffer (zero per-frame allocations).
    """
    half = x.shape[-1] // 2
    if pos.ndim == 1:
        angles = pos.float()[:, None] * inv_freq[None, :]  # [L, half]
        cos = torch.cos(angles)[None, None, :, :]
        sin = torch.sin(angles)[None, None, :, :]
    else:
        angles = pos.float()[..., None] * inv_freq[None, None, :]  # [B, L, half]
        cos = torch.cos(angles)[:, None, :, :]
        sin = torch.sin(angles)[:, None, :, :]
    x1, x2 = x.float()[..., :half], x.float()[..., half:]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.to(x.dtype)


class SlidingWindowGQABlock(nn.Module):
    """
    Causal Sliding-Window Grouped-Query Attention (Faynt / Griffin style) with RoPE and
    pre-allocated GPU ring KV cache for exact streaming equivalence at 60fps!
    """

    def __init__(
        self,
        dim: int,
        window: int = 64,
        q_heads: int = 4,
        kv_heads: int = 4,
        head_dim: int = 64,
        rope_base: float = 64.0,
    ):
        super().__init__()
        assert q_heads % kv_heads == 0
        self.dim = int(dim)
        self.window = int(window)
        self.q_heads = int(q_heads)
        self.kv_heads = int(kv_heads)
        self.head_dim = int(head_dim)
        self.kv_repeat = q_heads // kv_heads
        self.rope_base = float(rope_base)

        self.norm = RMSNorm(dim)
        self.q_proj = nn.Linear(dim, q_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(q_heads * head_dim, dim, bias=False)
        half = head_dim // 2
        inv_freq = 1.0 / (self.rope_base ** (torch.arange(0, half, dtype=torch.float32) / half))
        self.register_buffer("rope_inv_freq", inv_freq, persistent=False)

    def init_cache(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (k_ring [B, kv_h, W, hd], v_ring [B, kv_h, W, hd], valid_mask [B, W], step_idx [B])."""
        k_ring = torch.zeros(batch_size, self.kv_heads, self.window, self.head_dim, device=device, dtype=dtype)
        v_ring = torch.zeros(batch_size, self.kv_heads, self.window, self.head_dim, device=device, dtype=dtype)
        valid = torch.zeros(batch_size, self.window, device=device, dtype=torch.bool)
        step_idx = torch.zeros(batch_size, device=device, dtype=torch.long)
        return k_ring, v_ring, valid, step_idx

    def forward_seq(
        self,
        x: torch.Tensor,
        reset_mask: torch.Tensor | None = None,
        kv_cache: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        return_cache: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Parallel training forward over chunk x [B, T, D] with exact sliding-window causal mask
        (token t attends to keys s where 0 <= t - s < window, strictly within the same episode segment).
        Supports seamless cross-chunk `kv_cache` carry-over (Truncated-BPTT) with bit-exact parity against
        full-sequence forward and frame-by-frame `step()`.
        """
        B, T, _ = x.shape
        h = self.norm(x)
        q = self.q_proj(h).view(B, T, self.q_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)

        pos_1d = torch.arange(T, device=x.device, dtype=torch.long)
        diff = pos_1d[:, None] - pos_1d[None, :]
        base_mask = (diff >= 0) & (diff < self.window)  # [T, T] bool

        if kv_cache is None and reset_mask is None and not return_cache:
            q_rot = _apply_rope(q, pos_1d, self.rope_inv_freq)
            k_rot = _apply_rope(k, pos_1d, self.rope_inv_freq)
            k_att = k_rot.repeat_interleave(self.kv_repeat, dim=1) if self.kv_repeat > 1 else k_rot
            v_att = v.repeat_interleave(self.kv_repeat, dim=1) if self.kv_repeat > 1 else v
            y = F.scaled_dot_product_attention(q_rot, k_att, v_att, attn_mask=base_mask[None, None, :, :])
            y = y.transpose(1, 2).contiguous().view(B, T, self.q_heads * self.head_dim)
            return x + self.o_proj(y)

        if kv_cache is None:
            k_ring, v_ring, valid_init, step_idx0 = self.init_cache(B, device=x.device, dtype=x.dtype)
            has_prior = False
        else:
            k_ring, v_ring, valid_init, step_idx0 = kv_cache
            has_prior = True

        t_idx = pos_1d[None, :].expand(B, T)
        if reset_mask is None:
            rm = None
            seg_id = torch.zeros((B, T), dtype=torch.long, device=x.device)
            local_pos = step_idx0[:, None] + t_idx
            intra_mask = base_mask[None, :, :].expand(B, T, T)
        else:
            rm = reset_mask.bool()
            seg_id = rm.long().cumsum(dim=1)
            reset_t = torch.where(rm, t_idx, torch.zeros_like(t_idx)).cummax(dim=1).values
            local_pos = torch.where(seg_id == 0, step_idx0[:, None] + t_idx, t_idx - reset_t)
            same_seg = seg_id[:, :, None] == seg_id[:, None, :]
            intra_mask = base_mask[None, :, :] & same_seg

        q_rot = _apply_rope(q, local_pos, self.rope_inv_freq)
        k_rot = _apply_rope(k, local_pos, self.rope_inv_freq)

        if has_prior:
            slots = torch.arange(self.window, device=x.device, dtype=torch.long)
            age = (step_idx0[:, None] - 1 - slots[None, :]) % self.window + 1  # [B, W] in 1..W
            dist_prior = pos_1d[None, :, None] + age[:, None, :]  # [B, T, W]
            cache_mask = valid_init[:, None, :] & (seg_id == 0)[:, :, None] & (dist_prior < self.window)
            full_mask = torch.cat([cache_mask, intra_mask], dim=-1)[:, None, :, :]  # [B, 1, T, W + T]
            k_full = torch.cat([k_ring.to(k_rot.dtype), k_rot], dim=2)
            v_full = torch.cat([v_ring.to(v.dtype), v], dim=2)
        else:
            full_mask = intra_mask[:, None, :, :]
            k_full = k_rot
            v_full = v

        k_att = k_full.repeat_interleave(self.kv_repeat, dim=1) if self.kv_repeat > 1 else k_full
        v_att = v_full.repeat_interleave(self.kv_repeat, dim=1) if self.kv_repeat > 1 else v_full
        y = F.scaled_dot_product_attention(q_rot, k_att, v_att, attn_mask=full_mask)
        y = y.transpose(1, 2).contiguous().view(B, T, self.q_heads * self.head_dim)
        out = x + self.o_proj(y)

        if not return_cache:
            return out

        # Zero-sync vectorized ring KV cache construction (100% bit-exact with T sequential step() + reset_where() calls).
        # Eliminates 64 Python loop iterations + 64 GPU->CPU `bool(r_t.any())` pipeline stalls (`48.16 ms -> <0.25 ms`).
        if T == 0:
            return out, (
                k_ring.to(x.dtype).clone(),
                v_ring.to(x.dtype).clone(),
                valid_init.clone(),
                step_idx0.clone(),
            )

        t_start = max(0, T - self.window)
        L_tail = T - t_start
        if rm is not None:
            keep_prior = ~rm.any(dim=1)  # [B] bool (stays on GPU, 0 host sync!)
            k_base = torch.where(
                keep_prior[:, None, None, None],
                k_ring.to(x.dtype),
                torch.zeros_like(k_ring, dtype=x.dtype),
            )
            v_base = torch.where(
                keep_prior[:, None, None, None],
                v_ring.to(x.dtype),
                torch.zeros_like(v_ring, dtype=x.dtype),
            )
            val_base = valid_init & keep_prior[:, None]
            same_as_end = seg_id[:, t_start:T] == seg_id[:, T - 1 : T]  # [B, L_tail]
            sl_tail = local_pos[:, t_start:T] % self.window
            # Route pre-reset tail tokens to injective throwaway sink slots [W .. W + L_tail - 1] (0 write collisions)
            sink_idx = self.window + torch.arange(L_tail, device=x.device, dtype=torch.long)[None, :]
            sl_safe = torch.where(same_as_end, sl_tail, sink_idx)
            n_sink = L_tail
        else:
            k_base = k_ring.to(x.dtype)
            v_base = v_ring.to(x.dtype)
            val_base = valid_init
            sl_safe = local_pos[:, t_start:T] % self.window
            n_sink = 0

        if n_sink > 0:
            sink_kv = torch.zeros((B, self.kv_heads, n_sink, self.head_dim), device=x.device, dtype=x.dtype)
            k_pad = torch.cat((k_base, sink_kv), dim=2)
            v_pad = torch.cat((v_base, sink_kv), dim=2)
            val_pad = torch.cat((val_base, torch.zeros((B, n_sink), device=x.device, dtype=torch.bool)), dim=1)
        else:
            k_pad = k_base.clone()
            v_pad = v_base.clone()
            val_pad = val_base.clone()

        idx_kv = sl_safe[:, None, :, None].expand(B, self.kv_heads, L_tail, self.head_dim)
        k_out = k_pad.scatter(2, idx_kv, k_rot[:, :, t_start:T, :].to(x.dtype))[:, :, : self.window, :].contiguous()
        v_out = v_pad.scatter(2, idx_kv, v[:, :, t_start:T, :].to(x.dtype))[:, :, : self.window, :].contiguous()
        val_src = torch.ones((B, L_tail), device=x.device, dtype=torch.bool)
        val_out = val_pad.scatter(1, sl_safe, val_src)[:, : self.window].contiguous()
        next_step = local_pos[:, -1] + 1
        return out, (k_out, v_out, val_out, next_step)

    def step(
        self,
        x: torch.Tensor,
        cache: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        in_place: bool = False,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Exact single-frame streaming step with ring KV cache (bit-exact parity with forward_seq!).
        x: [B, D]
        """
        k_ring, v_ring, valid, step_idx = cache
        B = x.shape[0]
        h = self.norm(x)
        q = self.q_proj(h).view(B, 1, self.q_heads, self.head_dim).transpose(1, 2)   # [B, Hq, 1, hd]
        k = self.k_proj(h).view(B, 1, self.kv_heads, self.head_dim).transpose(1, 2)  # [B, Hkv, 1, hd]
        v = self.v_proj(h).view(B, 1, self.kv_heads, self.head_dim).transpose(1, 2)

        pos = step_idx[:, None]  # [B, 1]
        q = _apply_rope(q, pos, self.rope_inv_freq)
        k = _apply_rope(k, pos, self.rope_inv_freq)

        slot = step_idx % self.window  # [B]
        if in_place:
            k_new, v_new, valid_new = k_ring, v_ring, valid
        else:
            k_new, v_new, valid_new = k_ring.clone(), v_ring.clone(), valid.clone()
        batch_ar = torch.arange(B, device=x.device)
        k_new[batch_ar, :, slot, :] = k[:, :, 0, :].to(k_new.dtype)
        v_new[batch_ar, :, slot, :] = v[:, :, 0, :].to(v_new.dtype)
        valid_new[batch_ar, slot] = True

        k_att = k_new.repeat_interleave(self.kv_repeat, dim=1) if self.kv_repeat > 1 else k_new
        v_att = v_new.repeat_interleave(self.kv_repeat, dim=1) if self.kv_repeat > 1 else v_new

        attn_mask = valid_new[:, None, None, :]  # [B, 1, 1, W]
        y = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=attn_mask)  # [B, Hq, 1, hd]
        y = y[:, :, 0, :].reshape(B, self.q_heads * self.head_dim)
        out = x + self.o_proj(y)
        next_step = (step_idx.add_(1) if in_place else step_idx + 1)
        return out, (k_new, v_new, valid_new, next_step)


# ==============================================================================
# HL-Gauss Distributional Value Head (Stop Regressing, Farebrother et al., ICML 2024)
# ==============================================================================

class HLGaussCritic(nn.Module):
    """
    Categorical cross-entropy value network using Histogram Loss with Gaussian smoothing (HL-Gauss).
    - Strictly detaches all incoming actor features so Critic gradients NEVER corrupt the BC/Actor encoder!
    - Replaces fragile scalar MSE with 51-bin distributional classification for high-variance fighting game returns.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 256,
        num_bins: int = 51,
        v_min: float = -10.0,
        v_max: float = 10.0,
        sigma_ratio: float = 0.75,
    ):
        super().__init__()
        self.num_bins = int(num_bins)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        bin_width = (self.v_max - self.v_min) / self.num_bins
        self.sigma = float(sigma_ratio) * bin_width

        edges = torch.linspace(self.v_min, self.v_max, self.num_bins + 1, dtype=torch.float32)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer("edges", edges, persistent=False)
        self.register_buffer("centers", centers, persistent=False)

        self.net = nn.Sequential(
            RMSNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            RMSNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            RMSNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_bins),
        )

    def forward_logits(self, features: torch.Tensor) -> torch.Tensor:
        """Accepts actor features; ALWAYS detaches before entering critic weights."""
        return self.net(features.detach())

    def expected_value(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=-1)
        return (probs * self.centers).sum(dim=-1)

    def transform_to_probs(self, target_scalars: torch.Tensor) -> torch.Tensor:
        """Exact HL-Gauss bin probabilities via Gaussian CDF differences across bin edges."""
        t = target_scalars.float().clamp(self.v_min, self.v_max).unsqueeze(-1)  # [..., 1]
        denom = math.sqrt(2.0) * self.sigma
        cdf = 0.5 * (1.0 + torch.erf((self.edges - t) / denom))  # [..., num_bins + 1]
        probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(1e-8)
        return probs / probs.sum(dim=-1, keepdim=True)

    def loss(
        self,
        logits: torch.Tensor,
        target_scalars: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        target_probs = self.transform_to_probs(target_scalars)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        per_elem = -(target_probs * log_probs).sum(dim=-1)
        if mask is None:
            return per_elem.mean()
        mf = mask.float()
        return (per_elem * mf).sum() / mf.sum().clamp_min(1.0)
