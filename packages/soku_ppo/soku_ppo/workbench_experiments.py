from __future__ import annotations

import copy
import os
import time
from pathlib import Path

import torch

from . import checkpoint
from .config import ROOT, validate, config_hash
from .models import ActorCritic, device_for
from .rollout import advantages
from .policy_masking import normalize_policy_advantages, policy_sample_mask
from .training_controls import CONTROL_VERSION
from .training_diagnostics import policy_diagnostics
from .trainer import update
from .workbench_storage import write_json


def cache_batch(output: Path, package: dict, batch: dict) -> None:
    # 单一原子文件保证模型与轨迹不会在更新中途错配；只缓存最近一批。
    checkpoint.save({"version": CONTROL_VERSION, "package": package, "rollout": batch},
                    output / "workbench" / "latest_batch.pt")


def run_experiment(output: Path, destination: Path, options: dict, cancel, publish) -> dict:
    source = torch.load(output / "workbench" / "latest_batch.pt", map_location="cpu", weights_only=True)
    package, batch = copy.deepcopy(source["package"]), source["rollout"]
    if source.get("version") != CONTROL_VERSION or package["policy_version"] != batch["policy_version"]:
        raise ValueError("实验模型与采样批次不匹配")
    if config_hash(package["config"]["rewards"]) != batch["reward_hash"]:
        raise ValueError("实验奖励目标不匹配")
    checkpoint.save(source, destination / "source.pt")
    ppo = package["config"]["ppo"]
    ppo.update(training_preset=options.get("preset", "critic_only"),
               frozen_modules=options.get("frozen_modules", []),
               epochs=int(options.get("epochs", 10)), critic_extra_epochs=0)
    validate(package["config"])
    package["config"]["recording"]["reward_traces"] = False
    device = device_for(package["config"]["learner"]["device"])
    # 所有 epoch 使用这批数据的固定 GAE 目标，不通过反复调用 update 重新估算目标。
    model = ActorCritic(package["spec"]).to(device).eval()
    model.load_state_dict(package["weights"], strict=True)
    adv, target = advantages(batch["data"], ppo["gamma_per_frame"], ppo["gae_lambda"])
    adv = normalize_policy_advantages(adv, policy_sample_mask(batch["data"]))
    baseline = policy_diagnostics(model, batch, adv, target, ppo, device)
    baseline.pop("step_new_probability", None)
    del model
    rows = []
    report = {"id": destination.name, "status": "running", "options": options,
              "source_policy": package["policy_version"], "samples": len(target), "baseline": baseline, "epochs": rows,
              "execution": "local", "device": str(device)}
    started = time.monotonic()

    def epoch(metrics):
        rows.append(metrics)
        report["elapsed_seconds"] = time.monotonic() - started
        write_json(destination / "report.json", report)
        publish(copy.deepcopy(report))

    write_json(destination / "report.json", report)
    try:
        result, metrics = update(package, batch, str(device), epoch_callback=epoch, cancel_event=cancel)
        if cancel.is_set():
            raise InterruptedError("实验取消")
        result["config"]["paths"]["output"] = os.path.relpath(destination.resolve(), ROOT).replace("\\", "/")
        result["experiment_parent"] = {"policy_version": source["package"]["policy_version"], "id": destination.name}
        checkpoint.save(result, destination / "model.pt")
        report.update(status="completed", result=metrics, model="model.pt")
    except InterruptedError as error:
        report.update(status="cancelled", error=str(error))
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
    report["elapsed_seconds"] = time.monotonic() - started
    write_json(destination / "report.json", report)
    return report
