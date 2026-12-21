"""续训兼容性与参数变更审计；调参不会重新初始化模型或优化器动量。"""
from datetime import datetime
import math
import shutil

import torch

from .json_io import write_json


TUNABLE_PPO = frozenset(("learning_rate", "clip", "value_coef", "entropy_coef",
                         "max_grad_norm", "target_kl", "epochs", "minibatch_size",
                         "microbatch_size", "rollout_decisions"))
TUNABLE_PPO = TUNABLE_PPO | frozenset(("backbone_learning_rate", "critic_learning_rate",
    "critic_warmup_epochs", "policy_probe_samples", "old_log_prob_tolerance"))
TUNABLE_PPO = TUNABLE_PPO | frozenset(("kl_control_mode", "hard_kl_multiplier", "minibatch_kl_hard_multiplier"))
TUNABLE_PPO = TUNABLE_PPO | frozenset(("critic_fit_epochs",))
TUNABLE_SECTIONS = frozenset(("graph", "opponent", "restart", "torch_threads", "learner", "sampling"))


def config_changes(previous, current, prefix=""):
    changes = []
    for key in sorted(previous.keys() | current.keys()):
        path = f"{prefix}.{key}" if prefix else key
        old, new = previous.get(key), current.get(key)
        if key not in previous or key not in current:
            changes.append({"field": path, "previous": old, "current": new})
        elif isinstance(old, dict) and isinstance(new, dict):
            changes.extend(config_changes(old, new, path))
        elif old != new:
            changes.append({"field": path, "previous": old, "current": new})
    return changes


def validate_resume(package, expected_contract, config, checkpoint, output, sampling_envs,
                    allow_reward_change=False):
    if package.get("contract") != expected_contract:
        if package.get("contract", {}).get("control_semantics") != expected_contract.get("control_semantics"):
            raise ValueError("检查点仍使用旧飞翔控制语义；请保留原实验，使用新 BC 初始化新 PPO 实验或显式 --new")
        raise ValueError("续训动作/观测/模型合同不匹配；旧 Joint144、GRU-only、BC/IQL 权重不能直接加载到当前模型")
    if package.get("sampling_envs", 1) != sampling_envs:
        raise ValueError(f"续训采样窗口数不匹配：检查点 {package.get('sampling_envs', 1)}，当前 {sampling_envs}")
    if checkpoint.resolve().parent != output.resolve():
        raise ValueError("续训请使用原实验输出目录，以保留检查点、策略池和审计记录")
    previous = package.get("config")
    if not isinstance(previous, dict):
        raise ValueError("检查点缺少训练配置，无法确认续训兼容性")
    changes = config_changes(previous, config)
    reward_fields = {f"reward.{key}" for key in ("damage_reward", "damage_penalty", "round_reward")}
    if allow_reward_change:
        for row in changes:
            if row["field"] in reward_fields:
                value = row["current"]
                if (not isinstance(value, (int, float)) or isinstance(value, bool)
                        or not math.isfinite(value) or value < 0):
                    raise ValueError("奖励系数必须是非负有限数：" + row["field"])
    blocked = [row["field"] for row in changes
               if row["field"].split(".")[0] not in TUNABLE_SECTIONS
               and row["field"] not in {f"ppo.{key}" for key in TUNABLE_PPO}
               and not (allow_reward_change and row["field"] in reward_fields)]
    if blocked:
        raise ValueError("续训不支持变更以下配置：" + ", ".join(blocked)
                         + "；奖励系数变更需显式 --allow-reward-change，折扣和模型合同仍须保持一致")
    return changes


def backup_before_reward_change(checkpoint, changes):
    """奖励目标改变前保留原权重和配置；旧轨迹不能混进新的采样批次。"""
    if not any(row["field"].startswith("reward.") for row in changes):
        return None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup = checkpoint.with_name(f"last.before_reward_{stamp}.pt")
    shutil.copy2(checkpoint, backup)
    return backup


def apply_learning_rates(optimizer, config):
    # load_state_dict 会恢复旧学习率；恢复动量后显式应用本次配置，避免调参被悄悄覆盖。
    for group in optimizer.param_groups:
        group["lr"] = config.get({"backbone": "backbone_learning_rate", "critic": "critic_learning_rate"}
                                 .get(group.get("name"), "learning_rate"), config["learning_rate"])
        if "initial_lr" in group:
            group["initial_lr"] = group["lr"]


def restore_training_state(actor, learner, package):
    actor.load_state_dict(package["weights"])
    learner.optimizer.load_state_dict(package["optimizer"])
    apply_learning_rates(learner.optimizer, learner.config)
    learner.updates = package["updates"]
    learner.load_state_dict(package.get("learner_state"))
    torch.set_rng_state(package["rng"])


def record_resume(output, checkpoint, updates, changes):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    write_json(output / f"resume_config_{stamp}.json",
               {"checkpoint": str(checkpoint.resolve()), "updates": updates, "changes": changes})
    for row in changes:
        print(f"续训配置变更：{row['field']}：{row['previous']} -> {row['current']}", flush=True)
