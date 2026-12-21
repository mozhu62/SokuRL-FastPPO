from __future__ import annotations

import torch
from copy import copy
from torch.distributions import Categorical

from .exploration import distribution_settings


def masked_distribution(logits: torch.Tensor, observation: dict, settings: dict | None = None,
                        *, live_fast: bool = False) -> Categorical:
    if not torch.isfinite(logits).all():
        raise ValueError("Actor 原始 logits 含 NaN/Inf")
    mask = observation.get("action_mask")
    if mask is None:
        mask = torch.ones_like(logits, dtype=torch.bool)
    if mask.dtype != torch.bool or mask.shape != logits.shape or not mask.any(dim=-1).all():
        raise ValueError("动作遮罩必须与输出形状一致，且每个状态至少允许一个动作")
    cfg = distribution_settings(settings)
    options = {"validate_args": False} if live_fast else {}
    raw = Categorical(logits=logits.masked_fill(~mask, -torch.inf), **options)
    tempered = (raw if cfg["temperature"] == 1.0 else
                Categorical(logits=(logits / cfg["temperature"]).masked_fill(~mask, -torch.inf), **options))
    count = mask.sum(-1, keepdim=True)
    mix = cfg["uniform_mix"]
    # q=(1-eps)*softmax(logits/T)+eps*U(合法动作)。采样、log_prob、比率、KL和熵必须共用q。
    # 用logits构建Categorical，非法动作保持负无穷，不把log(0)带入有效分支的反向传播。
    if mix:
        uniform = mask.to(logits.dtype) / count
        probabilities = (1.0 - mix) * tempered.probs + mix * uniform
        safe = torch.where(mask, probabilities, torch.ones_like(probabilities))
        result = Categorical(logits=safe.log().masked_fill(~mask, -torch.inf), **options)
    else:
        # 实战已有显式有限值/遮罩校验，复用归一化结果；浅拷贝避免分布自引用形成循环。
        result = copy(tempered) if live_fast else Categorical(logits=tempered.logits)
        if live_fast:
            result.probs = tempered.probs
    result.raw_distribution = raw
    result.tempered_distribution = tempered
    result.valid_action_count = count.squeeze(-1)
    result.valid_action_mask = mask
    result.exploration_uniform_mix = mix
    result.reused_normalization = live_fast and not mix
    return result


def exploration_statistics(distribution: Categorical) -> dict[str, torch.Tensor]:
    count = distribution.valid_action_count
    maximum = count.to(distribution.probs.dtype).log()
    raw_entropy = distribution.raw_distribution.entropy()
    tempered_entropy = (raw_entropy if distribution.tempered_distribution is distribution.raw_distribution
                        else distribution.tempered_distribution.entropy())
    entropy = tempered_entropy if getattr(distribution, "reused_normalization", False) else distribution.entropy()
    denominator = maximum.clamp_min(1e-8)
    # 只有一个合法动作时没有探索空间；记为0并单独统计，不能假装达到了100%高熵。
    multiple = count > 1
    normalize = lambda value: torch.where(multiple, value / denominator, torch.zeros_like(value))
    return {"raw_policy_entropy": raw_entropy, "tempered_policy_entropy": tempered_entropy,
            "sampling_entropy": entropy, "raw_normalized_entropy": normalize(raw_entropy),
            "sampling_normalized_entropy": normalize(entropy), "maximum_legal_entropy": maximum,
            "legal_action_count": count,
            "minimum_action_probability": distribution.probs.masked_fill(
                ~distribution.valid_action_mask, torch.inf).amin(-1),
            "uniform_probability_floor": distribution.exploration_uniform_mix / count}


def policy_sample_mask(data: dict) -> torch.Tensor:
    mask = data.get("policy_trainable")
    if mask is None:
        return torch.ones(len(data["action"]), dtype=torch.bool)
    if mask.dtype != torch.bool or mask.shape != data["action"].shape:
        raise ValueError("策略样本标记必须为与动作列等长的布尔向量")
    return mask.cpu()


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.where(mask, values, torch.zeros_like(values)).sum() / mask.sum().clamp_min(1)


def normalize_policy_advantages(advantage: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # GAE 先使用完整时间链，只有策略目标的归一化和优化排除无效决策。
    selected = advantage[mask]
    if not selected.numel():
        return torch.zeros_like(advantage)
    normalized = (advantage - selected.mean()) / selected.std(unbiased=False).clamp_min(1e-6)
    return torch.where(mask, normalized, torch.zeros_like(normalized))
