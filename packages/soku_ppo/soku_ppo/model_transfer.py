from __future__ import annotations

import copy
import json
import torch

from soku_iql.bc_core.action_space import ACTION_COUNT, ACTION_SCHEMA
from soku_iql.bc_core.config import network_version_for
from soku_iql.bc_core.schema import POLICY_INPUT_SCHEMA, policy_input_manifest
from .models import ActorCritic, cpu_state
from .network_config import INITIALIZATION, NETWORK_VERSION, VOCABULARY_SCHEMA, model_config, memory_dim
from .exploration import settings_from_ppo


def make_spec(source_config: dict, normalization: dict, config: dict) -> dict:
    cfg = model_config(config.get("model"))
    return {"network_version": NETWORK_VERSION, "vocabulary_schema": VOCABULARY_SCHEMA,
            "model_config": cfg, "actor_network_version": network_version_for(cfg),
            "num_actions": ACTION_COUNT, "memory_dim": memory_dim(cfg),
            "input_schema": POLICY_INPUT_SCHEMA, "input_features": policy_input_manifest(),
            "ppo_observation_schema": POLICY_INPUT_SCHEMA,
            "tactical_features": policy_input_manifest()["tactical_state"], "tactical_dim": 9,
            "hp_scale": 1.0,
            "source_config": copy.deepcopy(source_config), "normalization": copy.deepcopy(normalization),
            "action_schema": ACTION_SCHEMA, "action_ids": list(range(ACTION_COUNT)),
            "action_execution": {"mode": "iql_joint144"},
            "policy_distribution": settings_from_ppo(config["ppo"])}


def partial_initialize(source: dict, config: dict):
    """严格加载 IQL/BC Actor；价值头从零初始化，不再迁移旧宏动作 PPO。"""
    if source.get("format") == NETWORK_VERSION:
        spec = source["spec"]
        model = ActorCritic(spec)
        model.load_state_dict(source["weights"], strict=True)
        return model, {"source_version": NETWORK_VERSION, "target_version": NETWORK_VERSION,
                       "loaded": list(source["weights"]), "newly_initialized": []}
    source_config = copy.deepcopy(source.get("config", {}))
    normalization = copy.deepcopy(source.get("normalization") or source.get("spec", {}).get("normalization"))
    if not normalization:
        raise ValueError("IQL checkpoint 缺少 normalization，无法保证在线状态与训练状态一致")
    spec = make_spec(source_config, normalization, config)
    model = ActorCritic(spec)
    networks = source.get("networks")
    if isinstance(networks, dict):
        actor_state = {k[len("actor."):]: v for k, v in networks.items() if k.startswith("actor.")}
        version = source.get("network_version") or source.get("actor_network_version") or "iql"
    elif isinstance(source.get("model"), dict):
        actor_state, version = source["model"], source.get("network_version", "bc")
    elif isinstance(source.get("model_state_dict"), dict):
        actor_state, version = source["model_state_dict"], source.get("model_architecture_version", "bc")
    else:
        raise ValueError("仅支持当前 IQL/BC checkpoint；旧宏指令 PPO 不再允许迁移")
    model.actor.load_state_dict(actor_state, strict=True)
    report = {"source_version": version, "target_version": NETWORK_VERSION,
              "loaded": ["actor." + key for key in actor_state],
              "newly_initialized": ["value_head.weight", "value_head.bias"],
              "new_parameter_counts": model.parameter_counts(), "initialization": copy.deepcopy(INITIALIZATION)}
    return model, report


def print_report(report: dict) -> None:
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
