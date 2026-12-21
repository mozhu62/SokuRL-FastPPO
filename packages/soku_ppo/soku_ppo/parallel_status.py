from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path


def _write_status(path: Path, snapshot: dict) -> bool:
    # 监控属于旁路；文件占用或磁盘暂不可写时让页面显示过期，不能中断训练。
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(json.dumps(snapshot, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        temporary.replace(path)
        return True
    except (OSError, ValueError, TypeError):
        return False
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def publish_waiting_status(path: Path, pids: list[int], started_at: float, message: str) -> None:
    """人工选人期间也更新心跳，避免页面显示上一场训练的状态。"""
    _write_status(path, {
        "schema": 1, "time": time.time(), "started_at": started_at,
        "stage": "waiting_game", "message": message, "trainer_pid": os.getpid(),
        "envs": [{"env_id": index, "pid": pid, "state": "waiting_game"}
                 for index, pid in enumerate(pids)],
    })


def publish_parallel_status(path: Path, *, stage: str, package: dict, pids: list[int],
                            statuses: dict, batches: dict, session: Path,
                            started_at: float, error: str = "", training_progress: dict | None = None) -> None:
    """主进程低频发布监控快照；文件替换保证网页不会读到半份 JSON。"""
    envs = []
    for index, pid in enumerate(pids):
        state = statuses.get(index, {})
        envs.append({
            "env_id": index, "pid": pid, "worker_pid": state.get("worker_pid"),
            "state": state.get("state", "starting"), "steps": state.get("steps", 0),
            "device": state.get("device"), "backend": state.get("inference_backend"),
            "submitted": index in batches,
        })
    ppo = package["config"]["ppo"]
    snapshot = {
        "schema": 1, "time": time.time(), "started_at": started_at,
        "stage": stage, "error": error, "trainer_pid": os.getpid(),
        "session": session.name, "policy_version": package["policy_version"],
        "updates": package["updates"], "env_steps": package["env_steps"],
        "warmup_completed": package.get("bc_warmup_matches_completed", 0),
        "warmup_target": ppo.get("bc_warmup_matches", 0),
        "rollout_steps": ppo["rollout_steps"], "epochs": ppo["epochs"],
        "reward_version": package["config"]["rewards"].get("event_detector_version"),
        "live_reward_events": bool(package["config"].get("recording", {}).get("live_reward_events", True)
                                   or (package["config"].get("ppo_debug", {}).get("enabled")
                                       and package["config"]["ppo_debug"].get("reward_events", True))),
        "wrong_block_penalty": package["config"]["rewards"].get("wrong_block", 0.0),
        "pressure_reward": package["config"]["rewards"].get("pressure", 0.0),
        "combo_reward": package["config"]["rewards"].get("combo_continue", 0.0),
        "envs": envs,
        "training_progress": training_progress,
    }
    _write_status(path, snapshot)
