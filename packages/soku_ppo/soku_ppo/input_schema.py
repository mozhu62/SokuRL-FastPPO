from __future__ import annotations

from soku_iql.bc_core.schema import POLICY_INPUT_SCHEMA, policy_input_manifest
import torch

INPUT_SCHEMA = POLICY_INPUT_SCHEMA
HP_SCALE = 1.0


def input_manifest() -> dict:
    return policy_input_manifest()


def validate_input_spec(spec: dict) -> None:
    if spec.get("input_schema") != INPUT_SCHEMA or spec.get("input_features") != input_manifest():
        raise ValueError("PPO 输入必须与当前 IQL 策略输入完全一致")


def observation_shapes(spec: dict) -> dict[str, tuple[int, ...]]:
    return {
        "state_continuous": (18,), "state_categorical": (5,),
        "state_optional_continuous": (4,), "state_optional_mask": (4,),
        "previous_joint_action_id": (), "previous_action_duration": (1,),
        "tactical_state": (9,),
        "self_skill_categorical": (4,), "self_skill_mask": (4,),
        "opponent_skill_categorical": (4,), "opponent_skill_mask": (4,),
        "self_object_numerical": (3, 8), "self_object_categorical": (3, 2), "self_object_mask": (3,),
        "opponent_object_numerical": (3, 8), "opponent_object_categorical": (3, 2), "opponent_object_mask": (3,),
    }


def observation_dtype(name: str) -> torch.dtype:
    """输入类型与 BC/IQL 保持一致；动作历史是嵌入索引，不是连续数值。"""
    if name.endswith("_mask"):
        return torch.bool
    if "categorical" in name or name == "previous_joint_action_id":
        return torch.long
    return torch.float32
