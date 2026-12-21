from __future__ import annotations

import copy

from soku_iql.bc_core.config import MODEL_DEFAULTS, context_frames_for, network_version_for

NETWORK_VERSION = "soku_ppo_iql_joint144_v1"
VOCABULARY_SCHEMA = "soku_iql_policy_inputs_v1"
INITIALIZATION = {"actor": "严格复用 IQL BCNetwork 参数布局", "critic": "orthogonal, gain=1.0"}


def model_config(values: dict | None = None) -> dict:
    values = values or {}
    unknown = set(values) - set(MODEL_DEFAULTS)
    if unknown:
        raise ValueError(f"model 包含未知 IQL 网络参数：{sorted(unknown)}")
    result = {**MODEL_DEFAULTS, **copy.deepcopy(values)}
    network_version_for(result)
    return result


def memory_dim(config: dict) -> int:
    # 网络接口仍接收扁平 TCN 历史；轨迹层使用无损重叠窗口存储。
    return (context_frames_for(config) - 1) * 229
