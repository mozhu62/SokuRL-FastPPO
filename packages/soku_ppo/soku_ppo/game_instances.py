from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import psutil


def _identity(path: Path) -> str:
    """Windows 路径不区分大小写；统一绝对路径后再用于进程归属判断。"""
    return os.path.normcase(os.path.realpath(path))


def _expected_executable(root: str | Path) -> Path:
    root = Path(root).expanduser().resolve()
    direct = root / "th123.exe"
    nested = root / "th123" / "th123.exe"
    matches = [path for path in (direct, nested) if path.is_file()]
    if len(matches) != 1:
        raise RuntimeError(f"游戏目录必须唯一包含 th123.exe 或 th123/th123.exe：{root}")
    return matches[0].resolve()


def _running_by_executable() -> dict[str, list[psutil.Process]]:
    result: dict[str, list[psutil.Process]] = {}
    for process in psutil.process_iter(["pid", "name", "exe", "create_time"]):
        try:
            if (process.info["name"] or "").lower() != "th123.exe" or not process.info["exe"]:
                continue
            result.setdefault(_identity(Path(process.info["exe"])), []).append(process)
        except (psutil.AccessDenied, psutil.NoSuchProcess, OSError):
            continue
    return result


def resolve_game_instances(
    roots: list[str | Path], *, launch_missing: bool, timeout: float = 30.0
) -> list[dict]:
    """按目录顺序解析游戏实例；PID 大小和窗口顺序均不参与绑定。"""
    if len(roots) not in (2, 4):
        raise ValueError("必须配置两个或四个游戏目录")
    executables = [_expected_executable(root) for root in roots]
    identities = [_identity(path) for path in executables]
    if len(set(identities)) != len(roots):
        raise ValueError("游戏目录必须指向不同的 th123.exe")

    running = _running_by_executable()
    launched: dict[str, int] = {}
    for executable, identity in zip(executables, identities):
        matches = running.get(identity, [])
        if len(matches) > 1:
            raise RuntimeError(f"同一游戏目录运行了多个实例，无法安全绑定：{executable} -> {[p.pid for p in matches]}")
        if not matches:
            if not launch_missing:
                raise RuntimeError(f"游戏尚未运行：{executable}；可添加 --launch-missing 自动启动")
            child = subprocess.Popen([str(executable)], cwd=executable.parent)
            launched[identity] = child.pid

    deadline = time.monotonic() + timeout
    while True:
        running = _running_by_executable()
        rows: list[dict] = []
        pending = []
        for index, (root, executable, identity) in enumerate(zip(roots, executables, identities)):
            matches = running.get(identity, [])
            if len(matches) > 1:
                raise RuntimeError(f"同一游戏目录运行了多个实例：{executable} -> {[p.pid for p in matches]}")
            if not matches:
                pending.append(str(executable))
                continue
            process = matches[0]
            rows.append({
                "env_id": index,
                "game_root": str(Path(root).expanduser().resolve()),
                "executable": str(executable),
                "game_pid": process.pid,
                "create_time": process.create_time(),
                "launched_now": launched.get(identity) == process.pid,
            })
        if not pending:
            if len({row["game_pid"] for row in rows}) != len(roots):
                raise RuntimeError("目录映射产生了重复 PID，拒绝启动训练")
            return rows
        if time.monotonic() >= deadline:
            raise TimeoutError(f"等待游戏进程启动超时：{pending}")
        time.sleep(0.2)


def save_instance_manifest(rows: list[dict], output: str | Path) -> Path:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "game_instances.json"
    path.write_text(json.dumps({"version": 1, "instances": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
