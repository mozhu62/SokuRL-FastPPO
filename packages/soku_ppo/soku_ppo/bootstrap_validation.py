from __future__ import annotations

import torch


def validate_bootstrap(data: dict, next_observations: dict | None = None) -> None:
    """截断允许 bootstrap，真正终局不允许；缺失下一状态不能伪装成终局。"""
    terminated = data["terminated"]
    boundary = data["boundary"]
    valid = data.get("next_observation_valid")
    for name, tensor in (("terminated", terminated), ("boundary", boundary),
                         ("next_observation_valid", valid)):
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.bool or tensor.shape != terminated.shape:
            raise ValueError(f"价值回推缺少有效布尔标记：{name}")
    missing = ~terminated & ~valid
    if missing.any():
        indices = missing.nonzero().flatten()[:8].tolist()
        raise ValueError(f"非终局样本缺少有效下一状态，拒绝价值回推；样本下标 {indices}")
    if (terminated & ~boundary).any():
        raise ValueError("终局必须同时切断 GAE 边界，不能跨小局传播回报")
    values = data["next_value"]
    if values.shape != terminated.shape or not torch.isfinite(values).all():
        raise ValueError("下一状态价值的形状或数值无效")
    if (values[terminated] != 0).any():
        raise ValueError("真正终局的 next_value 必须为零")
    if next_observations is None:
        return
    for name, tensor in next_observations.items():
        if not isinstance(tensor, torch.Tensor) or len(tensor) != len(terminated):
            raise ValueError(f"下一状态长度无效：{name}")
        selected = tensor[(~terminated).to(tensor.device)]
        if selected.is_floating_point() and not torch.isfinite(selected).all():
            raise ValueError(f"非终局下一状态包含 NaN/Inf：{name}")
        if name == "action_mask" and (selected.ndim != 2 or not selected.any(dim=-1).all()):
            raise ValueError("非终局下一状态没有任何合法动作，拒绝价值回推")
