"""采样与服务器 PPO 使用同一温度分布，确保旧概率和更新概率一致。"""
import math
import torch
from torch.distributions import Categorical


def masked_distribution(logits, mask, temperature=1.0):
    temperature = float(temperature)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("策略采样温度必须为有限正数")
    mask = mask.bool()
    if mask.shape != logits.shape or not mask.any(-1).all():
        raise ValueError("AgentAction Mask 必须与输出匹配且非空")
    return Categorical(logits=(logits / temperature).masked_fill(~mask, -torch.inf))
