from __future__ import annotations

import copy
import torch
from torch import nn

from soku_iql.bc_core.models import BCNetwork
from soku_iql.bc_core.config import context_frames_for, network_version_for
from .input_schema import validate_input_spec
from .network_config import INITIALIZATION, NETWORK_VERSION, VOCABULARY_SCHEMA, model_config, memory_dim
from .policy_masking import masked_distribution
from .exploration import distribution_settings
from .replay_precision import configure_policy_precision


def device_for(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA，但当前 PyTorch 没有可用 CUDA 设备")
    return torch.device(name)


class SokuActorCritic(nn.Module):
    """IQL Actor 原样作为 PPO 策略头，仅附加独立价值头。"""

    def __init__(self, spec: dict) -> None:
        super().__init__()
        configure_policy_precision()
        validate_input_spec(spec)
        if spec.get("network_version") != NETWORK_VERSION or spec.get("vocabulary_schema") != VOCABULARY_SCHEMA:
            raise ValueError("PPO/IQL 联合网络版本不兼容")
        cfg = model_config(spec["model_config"])
        self.spec = copy.deepcopy(spec)
        self.actor = BCNetwork(cfg, network_version_for(cfg))
        self.value_head = nn.Linear(cfg["fusion_dim"], 1)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)
        self.memory_dim = memory_dim(cfg)
        self.context_frames = context_frames_for(cfg)
        self.distribution_settings = distribution_settings(spec.get("policy_distribution"))
        self.initialization = copy.deepcopy(INITIALIZATION)

    def module_groups(self):
        return {"current_encoder": self.actor.current_encoder, "object_encoder": self.actor.object_encoder,
                "tcn": self.actor.tcn, "fusion": self.actor.fusion,
                "actor": self.actor.policy_head, "critic": self.value_head}

    def parameter_counts(self):
        result = {k: sum(p.numel() for p in m.parameters()) for k, m in self.module_groups().items()}
        result["total"] = sum(p.numel() for p in self.parameters())
        return result

    def initial_memory(self, batch_size: int, device=None):
        p = next(self.parameters())
        return torch.zeros(batch_size, self.memory_dim, device=device or p.device, dtype=p.dtype)

    def _unpack(self, memory):
        batch, history = memory.shape[0], self.context_frames - 1
        packed = memory.reshape(batch, history, 229)
        return packed[..., :228], packed[..., 228] > 0.5

    def _pack(self, states, valid):
        return torch.cat((states, valid[..., None].to(states.dtype)), -1).reshape(states.shape[0], -1)

    def _step(self, obs, memory, episode_start=None):
        state = self.actor.state_features(obs)
        history, valid = self._unpack(memory)
        if episode_start is not None:
            keep = ~episode_start.bool()
            history, valid = history * keep[:, None, None], valid & keep[:, None]
        window = torch.cat((history, state[:, None]), 1)
        mask = torch.cat((valid, torch.ones_like(valid[:, :1])), 1)
        temporal = self.actor.tcn(window, mask)[:, -1]
        current = self.actor.current_encoder.forward_features(state)
        objects = self.actor.encode_objects(obs)
        feature = self.actor.fusion(torch.cat((current, temporal, *objects), -1))
        logits, value = self.actor.policy_head(feature), self.value_head(feature).squeeze(-1)
        return logits, value, self._pack(window[:, 1:], mask[:, 1:]), feature

    def forward_step(self, obs, memory=None, episode_start=None, return_debug=False):
        if memory is None:
            memory = self.initial_memory(obs["state_continuous"].shape[0], obs["state_continuous"].device)
        logits, value, next_memory, feature = self._step(obs, memory, episode_start)
        result = (masked_distribution(logits, obs, self.distribution_settings), value, next_memory)
        if return_debug:
            return (*result, {"features": {"final_feature": feature.detach()}, "raw_logits": logits.detach(),
                              "critic_value": value.detach(), "feature_norms": {}, "shapes": {}})
        return result

    def forward_sequence(self, obs, initial_memory, valid, loss_mask=None, episode_starts=None, return_debug=False):
        # 此接口仅适用于连续游戏帧；稀疏决策轨迹必须通过 training_replay 使用逐决策历史。
        # 标准训练批次只在首帧重置且尾部 padding；因果 TCN 可一次计算整段，避免逐步重算历史。
        holes = bool((valid[:, 1:] & ~valid[:, :-1]).any())
        resets = episode_starts is not None and bool((episode_starts[:, 1:] & valid[:, 1:]).any())
        if not holes and not resets:
            state = self.actor.state_features(obs)
            history, history_valid = self._unpack(initial_memory)
            if episode_starts is not None:
                keep = ~episode_starts[:, 0].bool()
                history = history * keep[:, None, None]
                history_valid = history_valid & keep[:, None]
            window = torch.cat((history, state), 1)
            mask = torch.cat((history_valid, valid), 1)
            temporal = self.actor.tcn(window, mask)[:, history.shape[1]:]
            current = self.actor.current_encoder.forward_features(state)
            feature = self.actor.fusion(torch.cat((current, temporal, *self.actor.encode_objects(obs)), -1))
            raw_logits = self.actor.policy_head(feature)
            value = self.value_head(feature).squeeze(-1)
            result = (masked_distribution(raw_logits, obs, self.distribution_settings), value)
            if return_debug:
                return (*result, {"features": {"final_feature": feature.detach()},
                                  "raw_logits": raw_logits.detach(), "critic_value": value.detach(),
                                  "feature_norms": {}, "shapes": {}})
            return result
        # 非标准调用中若有段内重置或有效帧空洞，保留逐步路径，避免跨段传播历史。
        return self._forward_sequence_steps(obs, initial_memory, valid, episode_starts, return_debug)

    def _forward_sequence_steps(self, obs, initial_memory, valid, episode_starts, return_debug):
        memory, logits, values = initial_memory, [], []
        features = []
        for index in range(valid.shape[1]):
            step_obs = {k: v[:, index] for k, v in obs.items()}
            step_logits, step_value, candidate, feature = self._step(
                step_obs, memory, None if episode_starts is None else episode_starts[:, index])
            memory = torch.where(valid[:, index, None], candidate, memory)
            logits.append(step_logits)
            values.append(step_value)
            if return_debug:
                features.append(feature.detach())
        raw_logits, value = torch.stack(logits, 1), torch.stack(values, 1)
        result = (masked_distribution(raw_logits, obs, self.distribution_settings), value)
        if return_debug:
            return (*result, {"features": {"final_feature": torch.stack(features, 1)}, "raw_logits": raw_logits.detach(), "critic_value": value.detach(),
                              "feature_norms": {}, "shapes": {}})
        return result

    def forward(self, obs, memory=None, return_debug=False, episode_start=None):
        result = self.forward_step(obs, memory, episode_start, return_debug)
        return (result[0], result[1], result[3]) if return_debug else result[:2]


ActorCritic = SokuActorCritic


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def batch_observation(observation, device):
    return {k: torch.as_tensor(v).unsqueeze(0).to(device) for k, v in observation.items()}
