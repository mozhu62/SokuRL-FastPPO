from __future__ import annotations

from pathlib import Path

import yaml

from .config import resolve_path


_ALLOWED_FIELDS = {
    "game_roots", "pids", "launch_missing", "game_start_timeout", "training_config",
    "opponent", "ai_exe", "ai_source", "ai_script", "resume", "init_from", "output",
    "steps_per_env", "actor_device", "learner_device", "actor_threads", "timeout",
    "inference_schedule", "inference_hz", "inference_mode", "fused_single_frame",
    "learner_threads", "cache_frozen_features", "feature_cache_minibatch_size", "epochs",
    "bc_warmup_matches",
    "no_warmup",
    "pressure_reward", "combo_reward",
    "ppo_debug",
    "exploration_temperature", "exploration_uniform_mix", "entropy_coef",
}


def load_launch_config(path: str | Path) -> dict:
    """读取统一启动参数，并在创建进程前拒绝拼写错误或冲突配置。"""
    config_path = resolve_path(path)
    with config_path.open(encoding="utf-8") as stream:
        values = yaml.safe_load(stream) or {}
    if not isinstance(values, dict):
        raise ValueError("启动配置根节点必须是 YAML 映射")
    unknown = set(values) - _ALLOWED_FIELDS
    if unknown:
        raise ValueError("启动配置包含未知字段：" + ", ".join(sorted(unknown)))
    if "ppo_debug" in values and type(values["ppo_debug"]) is not bool:
        raise ValueError("启动配置的 ppo_debug 必须是 true/false；详细选项请写入 training_config")
    if "fused_single_frame" in values and type(values["fused_single_frame"]) is not bool:
        raise ValueError("启动配置的 fused_single_frame 必须是 true/false")
    if values.get("game_roots") is not None and values.get("pids") is not None:
        raise ValueError("启动配置中的 game_roots 和 pids 不能同时设置")
    if values.get("game_roots") is not None and len(values["game_roots"]) not in (2, 4):
        raise ValueError("启动配置必须提供两个或四个 game_roots")
    if values.get("pids") is not None and len(values["pids"]) not in (2, 4):
        raise ValueError("启动配置必须提供两个或四个 pids")
    if values.get("resume") is not None and values.get("init_from") is not None:
        raise ValueError("启动配置中的 resume 和 init_from 不能同时设置")
    # YAML 使用更清楚的 training_config，命令行仍兼容原来的 --config。
    if "training_config" in values:
        values["config"] = values.pop("training_config")
    return values
