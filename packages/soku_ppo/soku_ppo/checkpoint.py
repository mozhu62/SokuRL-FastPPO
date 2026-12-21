from __future__ import annotations

import copy
import os
import uuid
import shutil
from pathlib import Path

import torch

from .models import ActorCritic, cpu_state
from .model_transfer import partial_initialize
from .network_config import NETWORK_VERSION, model_config
from .training_setup import OPTIMIZER_SCHEMA
from .checkpoint_paths import require_checkpoint_file
from .exploration import validate_distribution_contract


def to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: to_cpu(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(to_cpu(v) for v in value)
    return copy.deepcopy(value)


def initial_package(model: ActorCritic, config: dict, report: dict | None = None) -> dict:
    return {
        "format": NETWORK_VERSION, "spec": copy.deepcopy(model.spec), "weights": cpu_state(model),
        "reference_weights": cpu_state(model),
        "optimizer": None, "optimizer_schema": OPTIMIZER_SCHEMA, "learner_rng": None, "actor_rng": None,
        "policy_version": 0, "updates": 0, "env_steps": 0, "game_frames": 0,
        "bc_warmup_matches_completed": 0,
        "config": copy.deepcopy(config), "initialization_report": copy.deepcopy(report or {}),
    }


def initialize_from(path: Path, config: dict, *, trusted_dqn: bool = False) -> dict:
    path = require_checkpoint_file(path)
    # 只有用户配置的本地 DQN 源允许读取旧版 pickle 元数据；PPO 始终使用安全加载。
    source = torch.load(path, map_location="cpu", weights_only=not trusted_dqn)
    model, report = partial_initialize(source, config)
    model.spec["source_name"] = path.name
    report["source_file"] = path.name
    result = initial_package(model, config, report)
    result["architecture_migrated_from"] = report["source_version"]
    result["parent_training"] = {key: source.get(key, 0) for key in ("updates", "env_steps", "training_step")}
    return result


def load(path: Path, config: dict | None = None) -> dict:
    path = require_checkpoint_file(path)
    package = torch.load(path, map_location="cpu", weights_only=True)
    if package.get("format") != NETWORK_VERSION:
        raise ValueError(
            "旧 PPO 不能当作新网络无损续训。请使用 --init-from 旧文件 --config configs/cpu_reimu.yaml，"
            "并使用新的 paths.output；这只迁移同形且同语义的嵌入表，重新开始 PPO。"
        )
    validate_distribution_contract(package)
    spec = package["spec"]
    if package.get("optimizer") is not None and package.get("optimizer_schema") != OPTIMIZER_SCHEMA:
        raise ValueError("checkpoint 优化器不是 Baseline 参数分组，禁止直接续训")
    if config is not None:
        if model_config(config["model"]) != spec["model_config"]:
            raise ValueError("网络配置与 checkpoint 不同；消融实验请更换输出目录并使用 --init-from")
        if spec.get("action_execution", {}).get("mode") != "iql_joint144":
            raise ValueError("续训不能改变命令执行时序；请保持actions配置一致")
    # 严格构建并加载，输入清单、词表版本和所有权重缺失都在开始采样前报错。
    with torch.random.fork_rng(devices=[]):
        model = ActorCritic(spec)
    model.load_state_dict(package["weights"], strict=True)
    if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError("checkpoint 含非有限权重")
    return package


def save(package: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("wb") as stream:
            torch.save(package, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def backup_action_migration(source: Path, output: Path) -> Path:
    """自动扩容前保留原始文件，避免后续训练覆盖 last.pt 后无法回到45动作版本。"""
    directory = output / "migration_backups"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{source.stem}.45actions.{uuid.uuid4().hex}.pt"
    with source.open("rb") as reader, target.open("xb") as writer:
        shutil.copyfileobj(reader, writer)
        writer.flush()
        os.fsync(writer.fileno())
    return target


def backup_exploration_change(source: Path, output: Path) -> Path:
    """改变探索分布前备份原checkpoint；只有用户启动续训时才写文件。"""
    directory = output / "migration_backups"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{source.stem}.before_exploration.{uuid.uuid4().hex}.pt"
    with source.open("rb") as reader, target.open("xb") as writer:
        shutil.copyfileobj(reader, writer)
        writer.flush()
        os.fsync(writer.fileno())
    return target
