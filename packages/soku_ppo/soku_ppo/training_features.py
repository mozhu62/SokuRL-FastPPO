"""冻结主干的单次更新特征缓存；不跨模型版本复用。"""
from __future__ import annotations

import time
import torch

from .training_replay import forward_recorded
from .policy_masking import masked_distribution
from .recurrent_batches import recurrent_batches


def actor_is_frozen(model):
    return not any(parameter.requires_grad for parameter in model.actor.parameters())


@torch.no_grad()
def build_feature_cache(model, rollout, config, device, *, minibatch_size=512,
                        progress_callback=None, cancel_event=None):
    if not actor_is_frozen(model):
        raise ValueError("主干未完全冻结，不能缓存训练特征")
    data = rollout["data"]
    count = len(data["action"])
    features = torch.empty((count, model.value_head.in_features), dtype=torch.float32)
    covered = torch.zeros(count, dtype=torch.bool)
    batches = recurrent_batches(data["boundary"], int(config["recurrent_sequence_length"]),
                                minibatch_size, torch.Generator().manual_seed(0),
                                int(config.get("recurrent_burn_in", 0)))
    started = time.monotonic()
    for number, batch in enumerate(batches, 1):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("特征预计算已取消，正式模型未修改")
        indices = batch.indices
        _, _, debug = forward_recorded(model,
            {key: value[indices].to(device) for key, value in rollout["observations"].items()},
            rollout["policy_memories"], indices,
            data["episode_start"][indices].to(device), return_debug=True)
        selected = indices[batch.loss_mask]
        if covered[selected].any():
            raise ValueError("特征缓存重复覆盖训练样本")
        features[selected] = debug["features"]["final_feature"][batch.loss_mask.to(device)].float().cpu()
        covered[selected] = True
        if progress_callback is not None:
            progress_callback({"active": True, "phase": "预计算冻结主干（本次更新只算一次）",
                               "minibatch": number, "minibatches": len(batches)})
    if not covered.all() or not torch.isfinite(features).all():
        raise ValueError("特征缓存不完整或含非有限数")
    return {"features": features, "seconds": time.monotonic() - started}


def forward_cached(model, cache, indices, observation, device, *, return_debug=False):
    if not actor_is_frozen(model):
        raise ValueError("主干已解冻，拒绝复用旧特征")
    feature = cache["features"][indices].to(device)
    logits = model.actor.policy_head(feature)
    values = model.value_head(feature).squeeze(-1)
    result = (masked_distribution(logits, observation, model.distribution_settings), values)
    if return_debug:
        return (*result, {"features": {"final_feature": feature}, "raw_logits": logits.detach()})
    return result
