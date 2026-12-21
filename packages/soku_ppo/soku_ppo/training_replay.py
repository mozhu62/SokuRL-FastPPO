"""按采样时保存的真实帧窗口重放决策，不把决策间隔当成一帧。"""
from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint

from .policy_memory_store import select_memories
from .policy_masking import masked_distribution
from .segment_replay import forward_segments


def _features(model, observation, memory, starts):
    logits, values, _, features = model._step(observation, memory, starts)
    return logits, values, features


def forward_recorded(model, observation, memories, indices, episode_starts,
                     *, return_debug=False, chunk_size=8):
    """保留原批次形状及损失归一化；分块重算激活，不改变优化器步数。"""
    if isinstance(memories, dict) and "raw_frames" in memories:
        if bool(episode_starts.any()):
            raise ValueError("完整原始帧窗口不能再使用清空历史标记")
        return forward_segments(model, observation, memories["raw_frames"], indices, return_debug=return_debug)
    shape = tuple(indices.shape)
    flat_indices = indices.reshape(-1)
    flat_obs = {name: value.reshape(-1, *value.shape[len(shape):])
                for name, value in observation.items()}
    starts = episode_starts.reshape(-1)
    device = starts.device
    logits, values, features = [], [], []
    use_checkpoint = torch.is_grad_enabled() and any(p.requires_grad for p in model.actor.parameters())
    for offset in range(0, flat_indices.numel(), chunk_size):
        end = offset + chunk_size
        chunk_obs = {name: value[offset:end] for name, value in flat_obs.items()}
        memory = select_memories(memories, flat_indices[offset:end]).to(device)
        # 3050 上只保留小块 TCN 激活；反传重新计算该块，仍累计完整 minibatch 的梯度。
        if use_checkpoint:
            row_logits, row_values, row_features = checkpoint(
                _features, model, chunk_obs, memory, starts[offset:end], use_reentrant=False)
        else:
            row_logits, row_values, row_features = _features(model, chunk_obs, memory, starts[offset:end])
        logits.append(row_logits)
        values.append(row_values)
        if return_debug:
            features.append(row_features.detach())
    raw_logits = torch.cat(logits).reshape(*shape, -1)
    value = torch.cat(values).reshape(shape)
    result = (masked_distribution(raw_logits, observation, model.distribution_settings), value)
    if return_debug:
        return (*result, {"features": {"final_feature": torch.cat(features).reshape(*shape, -1)},
                          "raw_logits": raw_logits.detach(), "critic_value": value.detach(),
                          "feature_norms": {}, "shapes": {}})
    return result
