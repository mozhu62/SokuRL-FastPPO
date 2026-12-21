"""推理专用帧缓存；原始轨迹及训练前向仍使用完整窗口。"""
from collections import OrderedDict
import numpy as np
import torch
from .streaming_tcn import DecisionStreamingTCN


def _overlap(old, new):
    for count in range(min(len(old), len(new)), 0, -1):
        if all(a is b for a, b in zip(old[-count:], new[:count])):
            return count
    return 0


def _features(model, frames, template, device):
    valid = torch.tensor([[frame is not None for frame in frames]], dtype=torch.bool, device=device)
    raw = {key: torch.as_tensor(np.stack([frame[key] if frame is not None else np.zeros_like(value)
                                        for frame in frames]), device=device)
           for key, value in template.items()}
    return model._frame_features(raw).unsqueeze(0), valid


def live_forward(model, observation):
    version = tuple(parameter._version for parameter in model.parameters())
    if getattr(model, "_live_version", None) != version:
        model._live_cache = OrderedDict()
        model._live_version = version
        model._live_core = DecisionStreamingTCN(model.temporal)
    key = tuple(int(value) for value in observation["history_stream"])
    window = observation["frame_history"]
    stable, current = window[:-1], window[-1]
    if current is None:
        raise ValueError("增量推理需要有效当前帧")
    entry = model._live_cache.pop(key, None)
    overlap = _overlap(entry["frames"], stable) if entry else 0
    cache = entry["temporal"] if overlap else None
    device = next(model.parameters()).device
    added = stable[overlap:]
    # 新增历史与当前帧一次编码、一次 TCN 前向，缓存只提交当前帧之前的部分。
    features, valid = _features(model, (*added, current), current, device)
    temporal, cache = model._live_core.forward(features, valid, cache)
    # 决策末帧可能被 Executor 装饰；只缓存之前的稳定帧，下一次用真实保存的末帧重算。
    model._live_cache[key] = {"frames": tuple(stable), "temporal": cache}
    while len(model._live_cache) > 8:
        model._live_cache.popitem(last=False)
    event = {name: torch.as_tensor(np.array(observation[name], copy=True), device=device).unsqueeze(0)
             for name in ("history", "history_block", "history_age")}
    history = model._event_features(event)
    encoded = model.body(torch.cat((features[:, -1], temporal[:, -1], history), -1))
    model.last_inference_cache = {"reused_frames": overlap, "encoded_frames": len(added) + 1}
    return model.actor(encoded), model.critic(encoded).squeeze(-1)
