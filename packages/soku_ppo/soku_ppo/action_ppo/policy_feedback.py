"""固定真实状态上的策略变化诊断；只读概率，不修改模型输出。"""
from collections import Counter
import hashlib
import numpy as np
import torch

from soku_ppo.action_level.actions import ACTION_ORDER
from .model import observation_batch
from .rollout_codec import pack_observations, unpack_observations


def parameter_snapshot(model):
    return {name: value.detach().cpu().clone() for name, value in model.named_parameters()
            if not name.startswith("critic.")}


def parameter_change(model, previous):
    totals = Counter()
    for name, value in model.named_parameters():
        if name not in previous:
            continue
        old, current = previous[name], value.detach().cpu()
        change = float((current.double()-old.double()).square().sum())
        group = "policy_head" if name.startswith("actor.") else "backbone"
        totals[group] += change
        totals["all"] += change
    return {key+"_l2_delta": amount**.5 for key, amount in totals.items()}


class PolicyFeedback:
    def __init__(self, count=96, state=None):
        self.count = count
        self.observations = []
        self.initial = None
        self.probe_id = None
        if state:
            self.observations = unpack_observations(state["observations"])
            self.initial = state["initial"].cpu().numpy()
            self.probe_id = state["probe_id"]

    def state_dict(self):
        if not self.observations:
            return None
        return dict(observations=pack_observations(self.observations),
                    initial=torch.from_numpy(self.initial), probe_id=self.probe_id)

    def prepare(self, rows):
        if self.observations:
            return
        # 包含 DA 可选状态，并保留均匀选出的其他真实状态；只改变诊断样本，不改变训练抽样。
        da = next(i for i, a in enumerate(ACTION_ORDER) if a.value == "DA")
        available = [i for i, row in enumerate(rows) if row["obs"]["mask"][da]]
        selected = set(np.linspace(0, len(rows)-1, min(self.count//2, len(rows)), dtype=int).tolist())
        if available:
            selected.update(available[i] for i in np.linspace(0, len(available)-1,
                            min(self.count//2, len(available)), dtype=int))
        self.observations = [rows[i]["obs"] for i in sorted(selected)]
        signature = [(rows[i]["source_action"], rows[i]["source_frame"], rows[i]["action"]) for i in sorted(selected)]
        self.probe_id = hashlib.sha256(str(signature).encode()).hexdigest()[:16]

    @torch.inference_mode()
    def probabilities(self, model, microbatch_size):
        model.eval()
        device = next(model.parameters()).device
        parts = [model.distribution(observation_batch(self.observations[i:i+microbatch_size], device))[0]
                 .probs.cpu().numpy() for i in range(0, len(self.observations), microbatch_size)]
        values = np.concatenate(parts)
        if self.initial is None:
            self.initial = values.copy()
        return values

    def report(self, before, after):
        masks = np.stack([obs["mask"] for obs in self.observations])
        actions = {}
        for i, action in enumerate(ACTION_ORDER):
            valid = masks[:, i]
            if not valid.any():
                continue
            actions[action.value] = dict(legal_states=int(valid.sum()),
                before=float(before[valid, i].mean()), after=float(after[valid, i].mean()),
                initial=float(self.initial[valid, i].mean()),
                mean_abs_change=float(np.abs(after[valid, i]-before[valid, i]).mean()),
                max_abs_change=float(np.abs(after[valid, i]-before[valid, i]).max()),
                increased_states=int((after[valid, i] > before[valid, i]+1e-4).sum()),
                decreased_states=int((after[valid, i] < before[valid, i]-1e-4).sum()),
                greedy_before=int((before[valid].argmax(-1) == i).sum()),
                greedy_after=int((after[valid].argmax(-1) == i).sum()))
        safe = np.maximum(after, 1e-30)
        kl = np.where(before > 0, before*(np.log(np.maximum(before, 1e-30))-np.log(safe)), 0).sum(-1)
        return dict(probe_id=self.probe_id, states=len(before),
            mean_kl=float(kl.mean()), greedy_changed=int((before.argmax(-1) != after.argmax(-1)).sum()),
            mean_probability_l1=float(np.abs(after-before).sum(-1).mean()), actions=actions)


def action_advantages(rows, advantages):
    result = {}
    for i, action in enumerate(ACTION_ORDER):
        indices = [j for j, row in enumerate(rows) if row["action"] == i]
        if not indices:
            continue
        result[action.value] = dict(requests=len(indices),
            mean_advantage=float(np.mean(advantages[indices])),
            negative_advantages=int((advantages[indices] < 0).sum()),
            damage_dealt=sum(rows[j].get("damage_dealt", 0) for j in indices),
            damage_received=sum(rows[j].get("damage_received", 0) for j in indices))
        executions = [rows[j].get("execution") or {} for j in indices]
        matched = [j for j in indices if (rows[j].get("execution") or {}).get("game_action_matched")]
        result[action.value].update(
            execution_recorded_requests=sum(bool(e) for e in executions),
            game_action_matched_requests=len(matched),
            native_transition_requests=sum(e.get("accepted_action_serial") is not None for e in executions),
            failed_requests=sum(e.get("result") in ("FAILED", "TIMEOUT") for e in executions),
            interrupted_requests=sum(e.get("result") == "INTERRUPTED" for e in executions),
            unresolved_requests=sum(not e or e.get("result") == "RUNNING" for e in executions),
            matched_mean_advantage=float(np.mean(advantages[matched])) if matched else None)
    return result
