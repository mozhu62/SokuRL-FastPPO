from __future__ import annotations

import copy

import torch

from .input_schema import validate_input_spec
from .macro_actions import COMMAND_IDS, MACRO_SCHEMA, MACRO_DEFAULTS, command_manifest
from .models import ActorCritic, cpu_state
from .suika_rules import RULE_VERSION


def migrate_legacy_actions(package: dict, config: dict | None) -> dict:
    old = package["spec"]
    if old.get("action_schema") != "suika_command_actions_v1":
        return package
    validate_input_spec(old)
    old_ids = old.get("action_ids")
    if old_ids != COMMAND_IDS[:45] or old.get("num_actions") != 45:
        raise ValueError("不是已知的45命令模型，禁止按尺寸猜测动作迁移")
    # 只允许动作头扩容；输入、主干尺寸和旧命令的物理按键含义必须保持一致。
    old_manifest = old.get("command_actions", [])
    fresh_manifest = command_manifest()
    if len(old_manifest) != 45 or any(
        any(a.get(key) != b.get(key) for key in ("id", "name", "directions", "button"))
        for a, b in zip(old_manifest, fresh_manifest)
    ):
        raise ValueError("旧命令输入语义不匹配，拒绝迁移")
    result = copy.deepcopy(package)
    spec = result["spec"]
    spec.update(action_schema=MACRO_SCHEMA, action_ids=list(COMMAND_IDS),
                command_actions=fresh_manifest, num_actions=len(COMMAND_IDS),
                cancel_rule_version=RULE_VERSION)
    spec["model_config"]["num_actions"] = len(COMMAND_IDS)
    spec["action_execution"] = {**MACRO_DEFAULTS, **spec["action_execution"]}
    if config is not None and config["model"] != spec["model_config"]:
        raise ValueError("动作扩容时不能同时改变主干网络配置")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(package["config"]["seed"]))
        model = ActorCritic(spec)
    template = cpu_state(model)
    output_keys = {"policy_head.2.weight", "policy_head.2.bias"}
    for group in ("weights", "reference_weights"):
        source = package.get(group)
        if source is None:
            continue
        if set(source) != set(template):
            raise ValueError(f"{group} 参数集合不匹配，禁止部分丢失主干")
        target = {}
        for key, fresh in template.items():
            saved = source[key]
            if not torch.isfinite(saved).all():
                raise ValueError(f"迁移源权重包含NaN/Inf：{key}")
            if key in output_keys:
                if saved.shape[0] != 45 or saved.shape[1:] != fresh.shape[1:]:
                    raise ValueError(f"旧动作头维度异常：{key}")
                value = fresh.clone()
                value[:45] = saved
                if key.endswith("bias"):
                    value[45:] = saved.mean() - 2.0
                target[key] = value
            elif saved.shape == fresh.shape:
                target[key] = saved.detach().cpu().clone()
            else:
                raise ValueError(f"主干参数形状改变：{key}，不能作为动作扩容续训")
        result[group] = target
    result.update(optimizer=None, learner_rng=None, policy_version=int(package["policy_version"]) + 1)
    result["config"]["model"] = copy.deepcopy(spec["model_config"])
    result["config"]["actions"] = copy.deepcopy(spec["action_execution"])
    result["action_migration"] = {
        "from": "suika_command_actions_v1", "to": MACRO_SCHEMA,
        "copied_actions": 45, "new_actions": len(COMMAND_IDS) - 45,
        "backbone_preserved": True, "optimizer_reset": True,
        "note": "保留旧logits参数不等于概率不变；新增动作与合法性mask会改变归一化分布。",
    }
    result["action_migrated_now"] = True
    return result
