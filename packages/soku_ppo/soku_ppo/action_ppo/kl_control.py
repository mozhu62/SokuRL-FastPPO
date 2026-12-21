"""用整批真实分布核对策略步长；高 KL 回滚保留参数与优化器的一致性。"""
import copy
import torch
from .model import observation_batch


class EpochCheckpoint:
    def __init__(self, model, optimizer):
        self.weights = {name: value.detach().clone() for name, value in model.state_dict().items()}
        self.optimizer = copy.deepcopy(optimizer.state_dict())

    def restore(self, model, optimizer):
        model.load_state_dict(self.weights, strict=True)
        optimizer.load_state_dict(self.optimizer)
        model.clear_inference_cache()


class ExactPolicyKL:
    def __init__(self, model, rows, microbatch_size, feature_cache=None):
        self.rows, self.microbatch_size = rows, microbatch_size
        self.feature_cache = feature_cache
        self.reference = self._probabilities(model)

    @torch.inference_mode()
    def _probabilities(self, model):
        training = model.training
        model.eval()
        device = next(model.parameters()).device
        try:
            if self.feature_cache:
                return self.feature_cache.distribution()[0].probs
            return torch.cat([model.distribution(observation_batch(
                [r["obs"] for r in self.rows[start:start+self.microbatch_size]], device))[0].probs
                for start in range(0, len(self.rows), self.microbatch_size)])
        finally:
            model.train(training)

    @torch.inference_mode()
    def measure(self, model):
        probabilities = self._probabilities(model)
        reference = self.reference
        values = torch.where(reference > 0, reference * (
            reference.clamp_min(1e-30).log()-probabilities.clamp_min(1e-30).log()), 0.).sum(-1).clamp_min(0.)
        if not torch.isfinite(values).all():
            raise FloatingPointError("完整策略 KL 出现非有限值")
        return dict(mean=float(values.mean()), p95=float(torch.quantile(values.float(), .95)), max=float(values.max()))
