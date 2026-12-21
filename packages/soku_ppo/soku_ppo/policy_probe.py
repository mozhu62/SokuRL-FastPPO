"""固定原始帧探针随检查点保存，避免把不同状态的概率变化当成学习。"""
import torch
from . import ppo_debug
from .training_replay import forward_recorded


def prepare_probe(package, rollout):
    existing = package.get("debug_policy_probe")
    if existing is not None:
        return existing
    memory = rollout["policy_memories"]
    if not isinstance(memory, dict) or "raw_frames" not in memory:
        return None
    count = len(rollout["data"]["action"])
    ids = torch.linspace(0, count - 1, min(4, count)).long().unique()
    history = memory["raw_frames"]
    size = history["window"]
    rows = history["starts"][ids, None] + torch.arange(size)[None]
    raw = {"format": "raw_frames_v1", "window": size,
           "observations": {name: value[rows].flatten(0, 1).clone() for name, value in history["observations"].items()},
           "starts": torch.arange(len(ids)) * size, "segments": torch.arange(len(ids))}
    return dict(created_version=package["policy_version"], action_ids=package["spec"]["action_ids"],
                observations={name: value[ids].clone() for name, value in rollout["observations"].items()},
                memories={"raw_frames": raw}, previous_probabilities=None)


@torch.no_grad()
def evaluate_probe(model, probe, version, device):
    if probe["action_ids"] != model.spec["action_ids"]:
        raise ValueError("固定状态探针动作空间不兼容")
    count = len(probe["observations"]["action_mask"])
    ids = torch.arange(count).reshape(count, 1)
    obs = {name: value[:, None].to(device) for name, value in probe["observations"].items()}
    distribution, values = forward_recorded(model, obs, probe["memories"], ids,
                                           torch.zeros((count, 1), dtype=torch.bool, device=device))
    probabilities = distribution.probs[:, 0].cpu()
    previous = probe.get("previous_probabilities")
    rows = []
    for index, probs in enumerate(probabilities):
        rows.append(dict(probe=index, value=float(values[index, 0]), probabilities=probs.tolist(),
                         grouped_probabilities=grouped_action_probabilities(probe["action_ids"], probs),
                         max_probability_change=float((probs - previous[index]).abs().max()) if previous is not None else None))
    updated = {**probe, "previous_probabilities": probabilities, "last_version": version}
    ppo_debug.emit(None, "POLICY_PROBE", dict(policy_version=version, created_version=probe["created_version"],
                                            state="candidate_not_committed", states=rows))
    return updated, rows


def grouped_action_probabilities(action_ids, probabilities):
    from .action_roles import action_group
    result = {}
    for action, probability in zip(action_ids, probabilities):
        label = action_group(action)
        result[label] = result.get(label, 0.0) + float(probability)
    return result
