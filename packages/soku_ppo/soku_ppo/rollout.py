from __future__ import annotations

import torch

from .bootstrap_validation import validate_bootstrap

from .decision_rules import DECISION_RULE_VERSION
from .input_schema import INPUT_SCHEMA
from soku_iql.bc_core.action_space import ACTION_SCHEMA
from .network_config import NETWORK_VERSION
from .exploration import distribution_settings
from .policy_memory_store import PolicyMemoryStore
from .frame_history import FrameHistoryStore
from .replay_precision import PRECISION_VERSION, assert_policy_precision


class Rollout:
    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.observations: list[dict] = []
        self.next_observations: list[dict] = []
        self.policy_memories = PolicyMemoryStore()
        self.raw_frames = FrameHistoryStore()
        self.metadata: list[dict] = []
        self.round_summaries: list[dict] = []

    def __len__(self) -> int:
        return len(self.rows)

    def append(self, observation: dict, *, action: int, log_prob: float, value: float,
               reward: float, next_value: float, frames: int, terminated: bool,
               metadata: dict, next_observation: dict | None = None,
               policy_memory: torch.Tensor | None = None, policy_trainable: bool = True,
               episode_start: bool = False, raw_policy_window=None) -> None:
        if not terminated and next_observation is None:
            raise ValueError("非终局决策必须提供真实下一状态；未闭合片段不能进入训练")
        if terminated and next_value != 0:
            raise ValueError("终局决策的下一状态价值必须为零")
        self.observations.append({k: v.detach().cpu().clone() for k, v in observation.items()})
        self.next_observations.append({k: next_observation[k].detach().cpu().clone() if next_observation is not None else torch.zeros_like(v, device="cpu") for k, v in observation.items()})
        self.rows.append(dict(action=action, log_prob=log_prob, value=value, reward=reward,
                              next_value=next_value, frames=frames, terminated=terminated,
                              boundary=terminated, next_observation_valid=next_observation is not None,
                              policy_trainable=bool(policy_trainable), episode_start=bool(episode_start)))
        self.policy_memories.append(policy_memory, metadata)
        self.raw_frames.append(raw_policy_window)
        self.metadata.append(metadata)

    def cut(self) -> None:
        # 失焦、丢帧和策略更换不能把两段不连续的体验串进同一条 GAE 链。
        if self.rows:
            self.rows[-1]["boundary"] = True
        self.raw_frames.last_keys = ()

    def extend(self, other: "Rollout") -> None:
        """把已经通过完整性检查的小局轨迹提交到训练批次。"""
        if not other.rows:
            return
        other.cut()
        self.rows.extend(other.rows)
        self.observations.extend(other.observations)
        self.next_observations.extend(other.next_observations)
        self.policy_memories.extend(other.policy_memories)
        self.raw_frames.extend(other.raw_frames)
        self.metadata.extend(other.metadata)
        self.round_summaries.extend(other.round_summaries)

    def export(self, *, policy_version: int, reward_hash: str, action_schema: str = ACTION_SCHEMA,
               action_ids: list[int] | None = None, execution_hash: str = "",
               policy_distribution: dict | None = None) -> dict:
        if not self.rows:
            raise ValueError("空轨迹不能更新 PPO")
        assert_policy_precision()
        self.cut()
        result = {
            "observations": {key: torch.stack([obs[key] for obs in self.observations]) for key in self.observations[0]},
            "next_observations": {key: torch.stack([obs[key] for obs in self.next_observations]) for key in self.observations[0]},
            "data": {key: torch.tensor([row[key] for row in self.rows]) for key in self.rows[0]},
            "metadata": self.metadata,
            "round_summaries": self.round_summaries,
            "policy_version": policy_version, "reward_hash": reward_hash,
            "numerical_precision": PRECISION_VERSION,
            "decision_rule_version": DECISION_RULE_VERSION,
            "input_schema": INPUT_SCHEMA,
            "network_version": NETWORK_VERSION,
            "ppo_observation_schema": INPUT_SCHEMA,
            "action_schema": action_schema, "action_ids": action_ids, "execution_hash": execution_hash,
            "policy_distribution": distribution_settings(policy_distribution),
        }
        if self.policy_memories.starts:
            if len(self.policy_memories.starts) != len(self.rows):
                raise ValueError("策略历史数量与轨迹决策数不一致")
            result["policy_memories"] = self.policy_memories.export()
            if self.raw_frames.starts:
                if len(self.raw_frames.starts) != len(self.rows):
                    raise ValueError("原始帧窗口数量与轨迹决策数不一致")
                result["policy_memories"]["raw_frames"] = self.raw_frames.export()
        return result


def advantages(data: dict, gamma: float, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    validate_bootstrap(data)
    values = data["value"].float()
    discounts = torch.pow(torch.tensor(gamma), data["frames"].float())
    delta = data["reward"].float() + discounts * (~data["terminated"].bool()).float() * data["next_value"].float() - values
    result = torch.zeros_like(values)
    following = torch.tensor(0.0)
    for i in range(len(values) - 1, -1, -1):
        following = delta[i] + discounts[i] * lam * (~data["boundary"][i].bool()).float() * following
        result[i] = following
    return result, result + values
