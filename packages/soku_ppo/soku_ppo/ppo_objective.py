"""训练器与最小学习回归共用的 PPO-Clip 策略目标。"""
import torch


def clipped_policy_terms(log_ratio, advantage, clip_range):
    ratio = log_ratio.exp()
    terms = torch.maximum(-advantage * ratio, -advantage * ratio.clamp(1 - clip_range, 1 + clip_range))
    return terms, ratio, (ratio - 1) - log_ratio
