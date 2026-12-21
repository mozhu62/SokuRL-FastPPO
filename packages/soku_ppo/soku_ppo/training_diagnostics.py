from __future__ import annotations

import torch

from .recurrent_batches import recurrent_batches
from .policy_masking import policy_sample_mask, exploration_statistics
from .value_diagnostics import value_metrics
from .training_replay import forward_recorded
from .training_features import forward_cached


@torch.no_grad()
def policy_diagnostics(model, rollout: dict, advantage: torch.Tensor, returns: torch.Tensor,
                       config: dict, device: torch.device, feature_norms: bool = False,
                       progress_callback=None, cancel_event=None, feature_cache=None) -> dict:
    """在同一批状态上比较采样动作的概率，不把出招频率变化冒充策略概率变化。"""
    data = rollout["data"]
    observations = rollout["observations"]
    n = len(data["action"])
    actor_samples = policy_sample_mask(data)
    predicted = torch.empty(n)
    new_probability = torch.empty(n)
    raw_logits = torch.empty(n, len(model.spec["action_ids"]))
    entropies = torch.empty(n)
    exploration_rows = {name: torch.empty(n) for name in (
        "raw_policy_entropy", "tempered_policy_entropy", "sampling_entropy",
        "raw_normalized_entropy", "sampling_normalized_entropy", "minimum_action_probability")}
    raw_probabilities = torch.empty(n, len(model.spec["action_ids"]))
    sampling_probabilities = torch.empty_like(raw_probabilities)
    norms = {}
    batches = recurrent_batches(
        data["boundary"], int(config["recurrent_sequence_length"]),
        int(config["minibatch_size"]), torch.Generator().manual_seed(0),
        int(config.get("recurrent_burn_in", 0)))
    for batch_index, batch in enumerate(batches):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("训练回放已取消，不提交未完成模型")
        indices = batch.indices
        mask = batch.loss_mask.to(device)
        if feature_cache is not None:
            distribution, values, debug = forward_cached(
                model, feature_cache, indices, {"action_mask": observations["action_mask"][indices].to(device)},
                device, return_debug=True)
        else:
            distribution, values, debug = forward_recorded(model,
                {name: value[indices].to(device) for name, value in observations.items()},
                rollout["policy_memories"], indices,
                data["episode_start"][indices].to(device), return_debug=True)
        selected = indices[batch.loss_mask]
        actions = data["action"][indices].long().to(device)
        new_probability[selected] = distribution.log_prob(actions)[mask].exp().cpu()
        predicted[selected] = values[mask].cpu()
        raw_logits[selected] = debug["raw_logits"][mask].cpu()
        entropies[selected] = distribution.entropy()[mask].cpu()
        raw_probabilities[selected] = distribution.raw_distribution.probs[mask].cpu()
        sampling_probabilities[selected] = distribution.probs[mask].cpu()
        for name, value in exploration_statistics(distribution).items():
            if name in exploration_rows:
                exploration_rows[name][selected] = value[mask].cpu()
        if feature_norms:
            for name, feature in debug["features"].items():
                norms[name + "_norm"] = norms.get(name + "_norm", 0.0) + float(feature[mask].float().norm(dim=-1).sum())
        if progress_callback is not None:
            progress_callback({"active": True, "phase": "更新后回放统计（不是继续对战）",
                               "minibatch": batch_index + 1, "minibatches": len(batches)})
    if not torch.isfinite(predicted).all() or not torch.isfinite(new_probability).all():
        raise ValueError("更新后回放出现非有限输出，拒绝提交模型")
    old_probability = data["log_prob"].float().cpu().exp()
    delta = new_probability - old_probability
    variance = returns.var(unbiased=False)
    result = {
        "explained_variance": float(1 - (returns - predicted).var(unbiased=False) / variance) if variance > 1e-8 else None,
        "positive_adv_samples": int(((advantage > 0) & actor_samples).sum()),
        "negative_adv_samples": int(((advantage < 0) & actor_samples).sum()),
    }
    result.update(value_metrics(predicted, returns, "critic_after_"))
    result["sampled_probability_max_change"] = float(delta.abs().max())
    valid_counts = observations["action_mask"].sum(-1).float()
    counts = torch.bincount(data["action"].long().cpu(), minlength=len(model.spec["action_ids"]))
    top = int(counts.argmax())
    result.update(logits_mean=float(raw_logits.mean()), logits_std=float(raw_logits.std(unbiased=False)),
                  policy_entropy=float(entropies.mean()), value_mean=float(predicted.mean()),
                  value_std=float(predicted.std(unbiased=False)),
                  valid_action_count_mean=float(valid_counts.mean()), valid_action_count_min=int(valid_counts.min()),
                  valid_action_count_max=int(valid_counts.max()), top_action_id=int(model.spec["action_ids"][top]),
                  top_action_frequency=float(counts[top]) / n,
                  feature_norms_recorded=float(feature_norms))
    result.update({name: value / n for name, value in norms.items()})
    # 更新后整批回放与优化过程均值分开命名；高熵不能只看混入均匀分布之后的数字。
    result.update({"post_" + name: float(value.mean()) for name, value in exploration_rows.items()})
    legal = observations["action_mask"].bool().cpu()
    result["action_exploration"] = []
    for index, raw in enumerate(model.spec["action_ids"]):
        allowed = legal[:, index]
        opportunities = int(allowed.sum())
        result["action_exploration"].append({
            "action_id": int(raw), "available": opportunities, "sampled": int(counts[index]),
            "selected_when_available": float(counts[index]) / max(1, opportunities),
            "raw_probability_when_available": float(raw_probabilities[allowed, index].mean()) if opportunities else 0.0,
            "sampling_probability_when_available": float(sampling_probabilities[allowed, index].mean()) if opportunities else 0.0,
        })
    result["action_histogram"] = [
        {"action_index": index, "action_id": int(raw), "count": int(counts[index]),
         "frequency": float(counts[index]) / n}
        for index, raw in enumerate(model.spec["action_ids"])]
    for name, selected in (("positive", advantage > 0), ("negative", advantage < 0)):
        selected = selected & actor_samples
        result[f"{name}_adv_probability_delta"] = float(delta[selected].mean()) if selected.any() else 0.0
    actions = data["action"].long().cpu()
    result["action_effects"] = []
    for index, raw in enumerate(model.spec["action_ids"]):
        selected = actions == index
        if not selected.any():
            continue
        eligible = selected & actor_samples
        count = int(eligible.sum())
        result["action_effects"].append({
            "raw_action": int(raw), "samples": int(selected.sum()),
            "policy_samples": count, "excluded_samples": int((selected & ~actor_samples).sum()),
            "positive_adv_share": float((advantage[eligible] > 0).float().mean()) if count else 0.0,
            "old_probability": float(old_probability[eligible].mean()) if count else 0.0,
            "new_probability": float(new_probability[eligible].mean()) if count else 0.0,
            "probability_delta": float(delta[eligible].mean()) if count else 0.0,
        })
    if any(not torch.isfinite(torch.tensor(value)) for value in result.values() if isinstance(value, float)):
        raise ValueError("训练诊断包含非有限数，拒绝提交")
    # 复用本来就会执行的整批回放，不为奖励追踪额外进行一次网络推理。
    result["step_new_probability"] = new_probability.tolist()
    return result
