from __future__ import annotations

import torch


def value_metrics(prediction: torch.Tensor, target: torch.Tensor, prefix: str) -> dict:
    """同批同目标统计；常数目标没有可解释方差，不能显示成 EV=0。"""
    prediction, target = prediction.detach().cpu().float(), target.detach().cpu().float()
    error = target - prediction
    variance = float(target.var(unbiased=False))
    mse = float(error.square().mean())
    return {
        prefix + "mse": mse, prefix + "mae": float(error.abs().mean()),
        prefix + "ev": 1 - float(error.var(unbiased=False)) / variance if variance > 1e-8 else None,
        prefix + "mean": float(prediction.mean()), prefix + "std": float(prediction.std(unbiased=False)),
        prefix + "baseline_mse_ratio": mse / variance if variance > 1e-8 else None,
        "critic_baseline_mse": variance, "critic_target_mean": float(target.mean()),
        "critic_target_std": variance ** .5,
    }
