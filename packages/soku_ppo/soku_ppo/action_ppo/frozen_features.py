"""冻结编码器时只编码一次完整256帧历史；每轮更新仍使用真实状态对应的特征。"""
import torch
import numpy as np
from .model import observation_batch
from .sampling_distribution import masked_distribution


class FrozenDecisionFeatures:
    def __init__(self, model, rows, microbatch_size):
        body = [p for name, p in model.named_parameters() if not name.startswith(("actor.", "critic."))]
        if any(p.requires_grad for p in body):
            raise ValueError("只有完全冻结的编码器可以复用训练特征")
        self.model = model
        device = next(model.parameters()).device
        with torch.no_grad():
            self.features = torch.cat([model.decision_features(observation_batch(
                [r["obs"] for r in rows[start:start+microbatch_size]], device)).detach()
                for start in range(0, len(rows), microbatch_size)])
            self.masks = torch.as_tensor(np.stack([r["obs"]["mask"] for r in rows]),
                                         dtype=torch.bool, device=device)

    def distribution(self, indices=None):
        features = self.features if indices is None else self.features[indices]
        mask = self.masks if indices is None else self.masks[indices]
        return masked_distribution(self.model.actor(features), mask,
            getattr(self.model, "policy_temperature", 1.)), self.model.critic(features).squeeze(-1)

    @property
    def megabytes(self):
        return (self.features.numel()*self.features.element_size()+self.masks.numel())/1024**2
