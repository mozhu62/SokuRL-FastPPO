"""连续真实帧的因果 TCN 回放，保持帧间隔及完整编码器梯度。"""
from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint

from .policy_masking import masked_distribution
from .replay_precision import assert_policy_precision, validate_rollout_precision


def _segments(history, indices, span=128):
    starts = history["starts"][indices.reshape(-1)].tolist()
    ids = history["segments"][indices.reshape(-1)].tolist()
    order = sorted(range(len(starts)), key=lambda i: (ids[i], starts[i]))
    groups = []
    for slot in order:
        if (not groups or ids[slot] != groups[-1][0] or
                starts[slot] - groups[-1][1] >= span):
            groups.append([ids[slot], starts[slot], starts[slot], []])
        groups[-1][2] = starts[slot]
        groups[-1][3].append((slot, starts[slot] - groups[-1][1] + history["window"] - 1))
    return groups


def _temporal(model, raw, valid, query_rows, query_frames):
    # 原始字段每个优化步骤重新编码；不能把上一个策略的 embedding 当成常量复用。
    states = model.actor.state_features(raw)
    return model.actor.tcn(states, valid)[query_rows, query_frames]


def forward_segments(model, observation, history, indices, *, return_debug=False):
    shape = tuple(indices.shape)
    flat_obs = {name: value.reshape(-1, *value.shape[len(shape):]) for name, value in observation.items()}
    device = flat_obs["state_continuous"].device
    groups = _segments(history, indices)
    window = history["window"]
    chunks, current, width = [], [], 0
    for group in groups:
        length = group[2] - group[1] + window
        if current and max(width, length) * (len(current) + 1) > 2048:
            chunks.append(current)
            current, width = [], 0
        current.append(group)
        width = max(width, length)
    if current:
        chunks.append(current)
    work = sum(len(chunk) * max(g[2] - g[1] + window for g in chunk) for chunk in chunks)
    # 普通连续 minibatch 直接反传；大量碎片才重算，避免默认把前向重复一遍。
    recompute = (work > 4096 and torch.is_grad_enabled() and
                 any(p.requires_grad for p in model.actor.parameters()))
    outputs, slots = [], []
    for chunk in chunks:
        lengths = torch.tensor([g[2] - g[1] + window for g in chunk])
        width = int(lengths.max())
        offsets = torch.arange(width)[None]
        valid = offsets < lengths[:, None]
        rows = torch.tensor([g[1] for g in chunk])[:, None] + offsets
        # padding 索引留在本段范围，绝不读取相邻环境的数据。
        rows = torch.minimum(rows, torch.tensor([g[2] + window - 1 for g in chunk])[:, None])
        raw = {name: value[rows].to(device) for name, value in history["observations"].items()}
        query_rows, query_frames = [], []
        for row, group in enumerate(chunk):
            for slot, frame in group[3]:
                slots.append(slot)
                query_rows.append(row)
                query_frames.append(frame)
        query_rows = torch.tensor(query_rows, device=device)
        query_frames = torch.tensor(query_frames, device=device)
        args = (model, raw, valid.to(device), query_rows, query_frames)
        outputs.append(checkpoint(_temporal, *args, use_reentrant=False) if recompute else _temporal(*args))
    inverse = torch.argsort(torch.tensor(slots, device=device))
    temporal = torch.cat(outputs)[inverse]
    state = model.actor.state_features(flat_obs)
    current = model.actor.current_encoder.forward_features(state)
    features = model.actor.fusion(torch.cat((current, temporal, *model.actor.encode_objects(flat_obs)), -1))
    logits = model.actor.policy_head(features).reshape(*shape, -1)
    values = model.value_head(features).reshape(shape)
    result = (masked_distribution(logits, observation, model.distribution_settings), values)
    if return_debug:
        return (*result, {"features": {"final_feature": features.detach().reshape(*shape, -1)},
                          "raw_logits": logits.detach(), "critic_value": values.detach(),
                          "feature_norms": {}, "shapes": {}})
    return result


def _window_reference(model, rollout, selected, device):
    history = rollout["policy_memories"]["raw_frames"]
    reference_logits = []
    for chosen in selected.split(8):
        rows = history["starts"][chosen, None] + torch.arange(history["window"])[None]
        raw = {name: value[rows].to(device) for name, value in history["observations"].items()}
        states = model.actor.state_features(raw)
        memory = model._pack(states[:, :-1], torch.ones(states.shape[:2], dtype=torch.bool, device=device)[:, :-1])
        current = {name: value[chosen].to(device) for name, value in rollout["observations"].items()}
        logits, _, _, _ = model._step(current, memory)
        reference_logits.append(logits)
    return torch.cat(reference_logits)


@torch.no_grad()
def check_replay(model, rollout, device):
    """在真实训练精度下检查历史、窗口等价性和采样概率，不切换计算后端。"""
    assert_policy_precision()
    validate_rollout_precision(rollout)
    history = rollout["policy_memories"]["raw_frames"]
    count = len(rollout["data"]["action"])
    # 每处连续取 8 个决策，既覆盖不同位置，也实际覆盖共享计算的分支。
    anchors = torch.linspace(0, max(0, count - 8), min(4, count)).long()
    indices = torch.unique((anchors[:, None] + torch.arange(min(8, count))).clamp_max(count - 1)).reshape(1, -1)
    obs = {name: value[indices].to(device) for name, value in rollout["observations"].items()}
    selected = indices.reshape(-1)
    end_rows = history["starts"][selected] + history["window"] - 1
    for name, value in history["observations"].items():
        if not torch.equal(value[end_rows], rollout["observations"][name][selected]):
            raise ValueError(f"决策观测与原始帧窗口末帧不一致：{name}")
    distribution, _, debug = forward_segments(model, obs, history, indices, return_debug=True)
    expected = _window_reference(model, rollout, selected, device)
    actual = debug["raw_logits"].reshape_as(expected)
    if not torch.allclose(actual, expected, atol=2e-3, rtol=2e-4):
        raise ValueError(f"统一 FP32 下连续帧与逐窗口不等价：logits 最大差值="
                         f"{(actual - expected).abs().max().item():.6g}；请检查历史和计算路径，拒绝优化")
    reference = masked_distribution(expected.reshape_as(debug["raw_logits"]), obs, model.distribution_settings)
    legal = obs.get("action_mask", torch.ones_like(distribution.logits, dtype=torch.bool))
    probability_error = (distribution.logits[legal] - reference.logits[legal]).abs()
    if not torch.isfinite(probability_error).all() or float(probability_error.max()) > 5e-3:
        raise ValueError(f"统一 FP32 下分段/逐窗口概率不一致：log_prob 最大差值="
                         f"{probability_error.max().item():.6g}；拒绝优化")
    actions = rollout["data"]["action"][indices].long().to(device)
    difference = (distribution.log_prob(actions) - rollout["data"]["log_prob"][indices].to(device)).abs()
    if not torch.isfinite(difference).all() or float(difference.max()) > 5e-3:
        raise ValueError(f"更新前实战/训练概率不一致：log_prob 最大差值={difference.max().item():.6g}；拒绝优化")
    return float(difference.max())
