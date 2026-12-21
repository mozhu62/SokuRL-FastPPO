from __future__ import annotations

import copy
import math


DISTRIBUTION_VERSION = "masked_temperature_uniform_v1"
EXPLORATION_DEFAULTS = {
    "exploration_temperature": 1.0,
    "exploration_uniform_mix": 0.0,
}


def distribution_settings(value: dict | None = None) -> dict:
    """缺少元数据的旧模型仍按 T=1、无保底解释，不能静默改变旧 log_prob 的语义。"""
    if value is not None and (not isinstance(value, dict) or
                              set(value) != {"version", "temperature", "uniform_mix"}):
        raise ValueError("策略分布元数据字段不完整或包含未知字段")
    settings = dict(value) if value is not None else {
        "version": DISTRIBUTION_VERSION, "temperature": 1.0, "uniform_mix": 0.0,
    }
    if settings["version"] != DISTRIBUTION_VERSION:
        raise ValueError("策略分布版本不兼容，请同步采样器和学习器")
    for name in ("temperature", "uniform_mix"):
        number = settings[name]
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number):
            raise ValueError(f"策略分布 {name} 必须为有限数")
        settings[name] = float(number)
    if not 0.1 <= settings["temperature"] <= 10.0:
        raise ValueError("ppo.exploration_temperature 必须在 0.1..10 内")
    if not 0.0 <= settings["uniform_mix"] <= 0.5:
        raise ValueError("ppo.exploration_uniform_mix 必须在 0..0.5 内，避免随机分支完全覆盖策略学习")
    return settings


def settings_from_ppo(ppo: dict) -> dict:
    return distribution_settings({
        "version": DISTRIBUTION_VERSION,
        "temperature": ppo.get("exploration_temperature", 1.0),
        "uniform_mix": ppo.get("exploration_uniform_mix", 0.0),
    })


def apply_distribution_settings(package: dict, config: dict) -> dict | None:
    previous = distribution_settings(package["spec"].get("policy_distribution"))
    current = settings_from_ppo(config["ppo"])
    package["spec"]["policy_distribution"] = current
    if current == previous:
        return None
    # 只换采样分布，不重置权重或优化器；调用方必须在无待更新旧轨迹的边界执行。
    old_version = int(package["policy_version"])
    package["policy_version"] = old_version + 1
    report = {"previous": previous, "current": current,
              "previous_policy_version": old_version, "policy_version": old_version + 1,
              "weights_preserved": True, "optimizer_preserved": True}
    package["exploration_change"] = copy.deepcopy(report)
    return report


def validate_distribution_contract(package: dict, rollout: dict | None = None) -> dict:
    settings = distribution_settings(package["spec"].get("policy_distribution"))
    if settings != settings_from_ppo(package["config"]["ppo"]):
        raise ValueError("模型采样分布与 PPO 配置不一致，拒绝用错误概率续训")
    if rollout is not None and distribution_settings(rollout.get("policy_distribution")) != settings:
        raise ValueError("轨迹的探索保底/温度与学习器不一致，请重新采样；旧 log_prob 不能重解释")
    return settings
