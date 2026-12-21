from __future__ import annotations

import torch
import copy
from .training_controls import apply_freezing, frozen_names

OPTIMIZER_SCHEMA = "soku_ppo_iql_joint144_adam_v1"


def prepare_optimizer(model, package: dict, warmup: bool) -> torch.optim.Adam:
    """新主干、策略记忆和价值头分别设置学习率；共享参数只登记一次。"""
    config = package["config"]["ppo"]
    encoder_modules = (model.actor.current_encoder, model.actor.object_encoder,
                       model.actor.tcn, model.actor.fusion)
    policy_modules = (model.actor.policy_head,)
    groups = [
        {"name": "encoder", "params": [p for module in encoder_modules for p in module.parameters()],
         "lr": config["encoder_lr"]},
        {"name": "policy", "params": [p for module in policy_modules for p in module.parameters()],
         "lr": config["actor_lr"]},
        {"name": "critic", "params": list(model.value_head.parameters()), "lr": config["critic_lr"]},
    ]
    ids = [id(parameter) for group in groups for parameter in group["params"]]
    if len(ids) != len(set(ids)) or set(ids) != {id(parameter) for parameter in model.parameters()}:
        raise ValueError("优化器参数分组重复或漏掉了新网络参数")
    optimizer = torch.optim.Adam(groups, eps=1e-5)
    if package.get("optimizer") is not None:
        if package.get("optimizer_schema") != OPTIMIZER_SCHEMA:
            raise ValueError("优化器布局与新网络不兼容，不能把旧优化器动量映射到新模块")
        # CPU 训练时 load_state_dict 可能复用张量存储，必须隔离正式模型的 Adam 动量。
        optimizer.load_state_dict(copy.deepcopy(package["optimizer"]))
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                state = optimizer.state.get(parameter, {})
                for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    if name in state and state[name].shape != parameter.shape:
                        raise ValueError(f"checkpoint 优化器动量形状不匹配：{name}")
    for group, name, rate in zip(optimizer.param_groups, ("encoder", "policy", "critic"),
                                 (config["encoder_lr"], config["actor_lr"], config["critic_lr"])):
        group.update(name=name, lr=rate)
    apply_freezing(model, frozen_names(config, warmup=warmup, updates=package["updates"]))
    return optimizer
