from __future__ import annotations

import math
import torch

CONTROL_VERSION = 1
MODULES = ("current_encoder", "object_encoder", "tcn", "fusion", "actor", "critic")
POLICY_MODULES = MODULES[:-1]
PRESETS = ("legacy", "joint", "critic_only", "heads_only", "custom")


def defaults(ppo: dict) -> None:
    ppo.setdefault("training_preset", "legacy")
    ppo.setdefault("frozen_modules", [])
    ppo.setdefault("critic_extra_epochs", 0)
    ppo.setdefault("no_warmup", False)


def validate_controls(ppo: dict) -> None:
    defaults(ppo)
    if type(ppo["no_warmup"]) is not bool:
        raise ValueError("ppo.no_warmup 必须为布尔值")
    if ppo["training_preset"] not in PRESETS:
        raise ValueError("未知训练预设")
    frozen = ppo["frozen_modules"]
    if not isinstance(frozen, list) or any(name not in MODULES for name in frozen) or len(set(frozen)) != len(frozen):
        raise ValueError("冻结模块必须来自七个已登记模块，不能重复")
    epochs = ppo["critic_extra_epochs"]
    if type(epochs) is not int or not 0 <= epochs <= 50:
        raise ValueError("Critic 额外轮数必须是 0～50 的整数")
    if ppo["training_preset"] == "custom" and set(frozen) == set(MODULES):
        raise ValueError("不能冻结全部模块后启动训练；请使用固定模型评估")
    if ppo["training_preset"] == "custom" and "critic" in frozen and epochs:
        raise ValueError("已冻结 Critic，不能同时开启 Critic 额外更新")


def frozen_names(ppo: dict, *, warmup: bool = False, updates: int = 0) -> set[str]:
    if warmup:
        # 对手切换的一次价值预热优先于普通训练预设，避免误更新策略主干。
        return set(POLICY_MODULES)
    preset = ppo.get("training_preset", "legacy")
    if preset == "critic_only":
        return set(POLICY_MODULES)
    if preset == "heads_only":
        return set(POLICY_MODULES[:-1])
    if preset == "custom":
        return set(ppo.get("frozen_modules", []))
    if preset == "joint":
        return set()
    return set(MODULES[:3]) if updates < ppo["freeze_encoder_updates"] else set()


def apply_freezing(model, frozen: set[str]) -> None:
    # 清空残留梯度；仅给零梯度仍可能被 Adam 的历史动量推动。
    for name, module in model.module_groups().items():
        module.requires_grad_(name not in frozen)
        for parameter in module.parameters():
            parameter.grad = None


def module_deltas(model, initial: dict, frozen: set[str]) -> dict:
    prefixes = {"current_encoder": "actor.current_encoder", "object_encoder": "actor.object_encoder",
                "tcn": "actor.tcn", "fusion": "actor.fusion",
                "actor": "actor.policy_head", "critic": "value_head"}
    result = {}
    for name, module in model.module_groups().items():
        prefix = prefixes.get(name, name)
        squared = sum(float((value.detach().cpu().float() - initial[prefix + "." + key].cpu().float()).square().sum())
                      for key, value in module.state_dict().items())
        result[name + "_parameter_delta_l2"] = math.sqrt(squared)
        result[name + "_frozen"] = float(name in frozen)
        if name in frozen and squared != 0:
            raise ValueError(f"冻结模块 {name} 的权重发生变化，拒绝提交")
    return result
