"""
Battle-Tested Decoupled FP32-Master AdamW Optimizer Setup for SuikaPolicyVNext (BC & PPO/League RL).

Follows standard deep RL & sequence modeling practice (AlphaStar, Slippi-AI, Faynt, Naruto Shūkai, CleanRL):
  - Native C++/HIP vectorized `torch.optim.AdamW` across the entire network (zero BC -> PPO optimizer handoff shock).
  - Hard FP32 master-weight check so mixed-precision (`torch.autocast(bfloat16)`) never loses updates to BF16 ULP rounding.
  - Strict decoupled weight decay grouping:
      * `decay` (`weight_decay = 1e-4`): 2D+ linear projection weight matrices ONLY.
      * `no_decay` (`weight_decay = 0.0`): all `nn.Embedding` tables (including `dual_film.opp_table`, preventing silent
        dense decay on unvisited rare action/object/card IDs), 1D biases, `RMSNorm` scales, `rglru.a_param`, and `*_empty` tokens.
  - Optional `film_stem_lr_mult` (e.g. `0.2` in PPO) for damped updates on `DualFiLM` and first-layer stems.
"""
from __future__ import annotations

from typing import List, Set, Tuple

import torch
import torch.nn as nn


class DecoupledAdamW(torch.optim.AdamW):
    """Native PyTorch `AdamW` with preserved `initial_lr` per group and `.set_lr_scale(scale)` scheduler helper."""

    def __init__(self, params, **kwargs):
        super().__init__(params, **kwargs)
        for group in self.param_groups:
            group.setdefault("initial_lr", float(group["lr"]))

    def set_lr_scale(self, scale: float) -> None:
        """Apply a unified warmup/cosine multiplier `scale >= 0` across all parameter groups."""
        s = float(scale)
        for group in self.param_groups:
            group["lr"] = float(group["initial_lr"]) * s


# Backward-compatible class alias
MuonAdamW = DecoupledAdamW


def build_adamw(
    model: nn.Module,
    *,
    lr: float = 3e-4,
    betas: Tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-6,
    weight_decay: float = 1e-4,
    film_stem_lr_mult: float = 1.0,
) -> DecoupledAdamW:
    """
    Construct standard decoupled `AdamW` for both Stage-1/2 BC and PPO/League RL.
    Raises `ValueError` if any trainable parameter is not `torch.float32` (use `torch.autocast(bfloat16)` for mixed precision).
    """
    embedding_param_ids: Set[int] = set()
    for mod in model.modules():
        if isinstance(mod, nn.Embedding):
            for p in mod.parameters(recurse=False):
                embedding_param_ids.add(id(p))

    slow_prefixes = ("dual_film.", "s_self.", "s_opp.", "s_rel.", "s_card.", "s_weather.", "en_in.", "bg_in.")
    use_diff_lr = abs(float(film_stem_lr_mult) - 1.0) > 1e-9

    main_decay: List[nn.Parameter] = []
    main_no_decay: List[nn.Parameter] = []
    slow_decay: List[nn.Parameter] = []
    slow_no_decay: List[nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dtype != torch.float32:
            raise ValueError(
                f"Parameter {name!r} has dtype {p.dtype}, expected torch.float32 master weights "
                "(keep model weights in FP32 and use torch.autocast(dtype=torch.bfloat16) during training)."
            )
        is_decay = p.ndim >= 2 and (id(p) not in embedding_param_ids) and ("norm" not in name.lower())
        is_slow = use_diff_lr and name.startswith(slow_prefixes)
        if is_slow:
            (slow_decay if is_decay else slow_no_decay).append(p)
        else:
            (main_decay if is_decay else main_no_decay).append(p)

    base_lr = float(lr)
    slow_lr = base_lr * float(film_stem_lr_mult)
    wd = float(weight_decay)

    groups = []
    if main_decay:
        groups.append({"params": main_decay, "lr": base_lr, "initial_lr": base_lr, "weight_decay": wd, "group_name": "decay"})
    if main_no_decay:
        groups.append({"params": main_no_decay, "lr": base_lr, "initial_lr": base_lr, "weight_decay": 0.0, "group_name": "no_decay"})
    if slow_decay:
        groups.append({"params": slow_decay, "lr": slow_lr, "initial_lr": slow_lr, "weight_decay": wd, "group_name": "slow_decay"})
    if slow_no_decay:
        groups.append({"params": slow_no_decay, "lr": slow_lr, "initial_lr": slow_lr, "weight_decay": 0.0, "group_name": "slow_no_decay"})

    return DecoupledAdamW(groups, lr=base_lr, betas=betas, eps=float(eps), weight_decay=wd)


def build_muon_adamw(
    model: nn.Module,
    *,
    lr: float = 3e-4,
    adamw_lr: float | None = None,
    betas: Tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-6,
    weight_decay: float = 1e-4,
    film_stem_lr_mult: float = 1.0,
    **_deprecated_kwargs,
) -> DecoupledAdamW:
    """Backward-compatible alias forwarding directly to `build_adamw` (Muon has been excised in favor of pure AdamW)."""
    eff_lr = float(lr if adamw_lr is None else adamw_lr)
    return build_adamw(
        model,
        lr=eff_lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
        film_stem_lr_mult=film_stem_lr_mult,
    )
