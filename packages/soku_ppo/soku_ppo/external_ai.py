from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from .opponent_bridge import OpponentBridge, SnapshotBusyError


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def prepare(source: Path, output: Path, pids: list[int], script: str, ai_exe: Path) -> dict:
    from .action_level.live_profiles import require_distinct_profiles
    source, output, ai_exe = source.resolve(), output.resolve(), ai_exe.resolve()
    if len(pids) not in (1, 2, 4) or len(set(pids)) != len(pids) or any(pid <= 0 for pid in pids):
        raise ValueError("只允许一个验证环境或两个/四个独立游戏 PID")
    if output.exists() or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("隔离输出目录必须不存在，且不能与原神 AI 目录互相包含")
    if not ai_exe.is_file() or b"SOKU_OPPONENT_BRIDGE_V1" not in ai_exe.read_bytes():
        raise ValueError("拒绝旧版神 AI：--ai-exe 必须是重新构建的桥接版程序")
    entry = (source / script).resolve()
    if not entry.is_relative_to(source / "script") or not entry.is_file():
        raise ValueError("脚本必须是 source/script 目录内存在的文件")
    relative = entry.relative_to(source).as_posix()
    if not relative.isascii() or any(c in relative for c in '\r\n"'):
        raise ValueError("神 AI 使用旧版解析器，请使用 ASCII 相对脚本路径")
    profiles = {}
    for pid in pids:
        # 在启动进程或复制隔离目录之前检查真实机签，不能从角色或控制边推断机签独立。
        profiles[pid] = require_distinct_profiles(pid)
        bridge = OpponentBridge(pid)
        try:
            state = bridge.snapshot()
            if (state["scene"], state["battle_mode"], state["battle_submode"]) != (5, 3, 1) or state["bridge_age_ms"] > 1000:
                raise RuntimeError(f"游戏 {pid} 必须正在本地 VS PLAYER / PLAYING2 中正常运行")
        finally:
            bridge.close()
    script_files = {p.relative_to(source).as_posix(): digest(p) for p in sorted((source / "script").rglob("*")) if p.is_file()}
    metadata = {"kind": "external_ai", "protocol": 1, "upstream": "click3/th123_ai",
                "upstream_commit": "4cd9d204f353dd10d3c483dcea1b429d341171de",
                "exe_sha256": digest(ai_exe), "script": relative, "script_sha256": digest(entry),
                "script_tree_sha256": hashlib.sha256(json.dumps(script_files, sort_keys=True).encode()).hexdigest()}
    manifest = {"version": 2, "source": str(source), "output": str(output), "opponent": metadata, "environments": []}
    output.mkdir(parents=True)
    for index, pid in enumerate(pids):
        directory = output / f"env_{index}"
        # 不复制旧 exe/DLL 或地址覆盖配置，原安装目录保持只读。
        shutil.copytree(source / "script", directory / "script")
        for item in source.glob("*.txt"):
            shutil.copy2(item, directory / item.name)
        shutil.copy2(ai_exe, directory / "th123_ai_bridge.exe")
        (directory / "dev.ini").write_text("[Option]\nPlayer=2\nMyWindowActive=0\nAppDownExit=0\n", encoding="ascii")
        manifest["environments"].append({"env_id": index, "game_pid": pid, "directory": str(directory),
                                         "profiles": profiles[pid], "handshake": False})
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


class ExternalAIGroup:
    """只管理本次启动的子进程，退出时绝不关闭游戏。"""

    def __init__(self, manifest: dict):
        self.manifest = manifest
        self.children, self.bridges, self.logs = [], [], []
        self.last_log = 0.0
        self.recovery_since = {}
        self.snapshot_wait_since = {}
        self.transition_seen = set()
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self.gate_name = f"Local\\SokuTraining.Start.v1.{os.getpid()}.{time.time_ns()}"
        self.kernel32.CreateEventW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_bool, ctypes.c_wchar_p]
        self.kernel32.CreateEventW.restype = ctypes.c_void_p
        self.kernel32.SetEvent.argtypes = [ctypes.c_void_p]
        self.kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        self.gate = self.kernel32.CreateEventW(None, True, False, self.gate_name)
        if not self.gate:
            raise ctypes.WinError(ctypes.get_last_error())

    def __enter__(self):
        try:
            for entry in self.manifest["environments"]:
                directory = Path(entry["directory"])
                if digest(directory / "th123_ai_bridge.exe") != self.manifest["opponent"]["exe_sha256"]:
                    raise RuntimeError("准备后的神 AI 程序摘要变化，拒绝启动")
                self.bridges.append(OpponentBridge(entry["game_pid"]))
                log = (directory / "ai.log").open("ab", buffering=0)
                self.logs.append(log)
                child = subprocess.Popen([str(directory / "th123_ai_bridge.exe"), "--pid", str(entry["game_pid"]),
                                          "--player", "2", "--input-backend", "bridge", "--script", self.manifest["opponent"]["script"],
                                          "--start-gate", self.gate_name],
                                         cwd=directory, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                         creationflags=subprocess.CREATE_NO_WINDOW)
                self.children.append(child)
                entry["ai_pid"] = child.pid
                self._save_manifest()
            deadline = time.monotonic() + 15
            while True:
                try:
                    self.check(handshake=True, muted=True)
                    break
                except RuntimeError:
                    if any(p.poll() is not None for p in self.children) or time.monotonic() >= deadline:
                        raise
                    time.sleep(0.05)
            for entry in self.manifest["environments"]:
                entry["handshake"] = True
            self._save_manifest()
            return self
        except BaseException as error:
            self.manifest["error"] = f"{type(error).__name__}: {error}"
            self.__exit__(None, None, None)
            self._save_manifest()
            raise

    def _save_manifest(self):
        (Path(self.manifest["output"]) / "manifest.json").write_text(
            json.dumps(self.manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    def check(self, *, handshake: bool = False, muted: bool = False) -> list[dict]:
        if self.user32.GetAsyncKeyState(0x79) & 0x8000:
            raise KeyboardInterrupt
        rows = []
        for index, (child, bridge) in enumerate(zip(self.children, self.bridges)):
            try:
                state = bridge.snapshot()
            except SnapshotBusyError:
                # 50ms 是单次读取预算；允许调度竞争重试，但持续一秒仍按失联处理。
                # 不复用旧快照，也不把未读到的状态伪装成健康回执。
                since = self.snapshot_wait_since.setdefault(index, time.monotonic())
                if handshake or child.poll() is not None or time.monotonic()-since >= 1:
                    raise
                rows.append(dict(game_pid=bridge.pid, lifecycle="waiting_snapshot",
                                 wait_seconds=time.monotonic()-since))
                continue
            self.snapshot_wait_since.pop(index, None)
            if not handshake and (state["scene"] != 5 or state["bridge_age_ms"] > 1000):
                self.transition_seen.add(index)
                since = self.recovery_since.setdefault(index, time.monotonic())
                if time.monotonic() - since > 120:
                    raise RuntimeError(f"游戏 {bridge.pid} 场景切换超过 120 秒，停止等待")
                rows.append({**state, "lifecycle": "waiting_scene"})
                continue
            if child.poll() is not None:
                entry = self.manifest["environments"][index]
                directory = Path(entry["directory"])
                # 仅恢复桥接心跳中断造成的退出；脚本崩溃和身份错误仍停止训练。
                tail = (directory / "ai.log").read_bytes()[-32768:]
                if not handshake and child.returncode == 2 and b"game bridge heartbeat expired" in tail:
                    since = self.recovery_since.setdefault(index, time.monotonic())
                    if time.monotonic() - since > 120:
                        raise RuntimeError(f"游戏 {bridge.pid} 对手恢复超时")
                    replacement = subprocess.Popen(
                        [str(directory / "th123_ai_bridge.exe"), "--pid", str(bridge.pid),
                         "--player", "2", "--input-backend", "bridge", "--script", self.manifest["opponent"]["script"],
                         "--start-gate", self.gate_name],
                        cwd=directory, stdin=subprocess.DEVNULL, stdout=self.logs[index], stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NO_WINDOW)
                    self.children[index] = replacement
                    entry["ai_pid"] = replacement.pid
                    self._save_manifest()
                    rows.append({**state, "lifecycle": "restarting"})
                    continue
                raise RuntimeError(f"神 AI {child.pid} 已退出（{child.returncode}），整组停止；查看对应 ai.log")
            if not handshake and index in self.recovery_since:
                if state["sender_pid"] != child.pid or state["heartbeat_age_ms"] > 1000:
                    if time.monotonic() - self.recovery_since[index] > 120:
                        raise RuntimeError(f"游戏 {bridge.pid} 对手重新握手超时")
                    rows.append({**state, "lifecycle": "handshaking"})
                    continue
                self.recovery_since.pop(index, None)
            # 场景判定与健康检查使用同一份一致快照，避免重复采样引入竞争和状态跳变。
            rows.append(bridge.health(child.pid, handshake=handshake, muted=muted, state=state))
        now = time.monotonic()
        if now - self.last_log >= 0.5:
            with (Path(self.manifest["output"]) / "health.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps({"time": time.time(), "environments": rows}, ensure_ascii=False) + "\n")
            self.last_log = now
        return rows

    def release(self) -> None:
        """所有控制器就绪后一次性放行四个神 AI 的逻辑输入。"""
        if not self.kernel32.SetEvent(self.gate):
            raise ctypes.WinError(ctypes.get_last_error())

    def wait_active(self, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while True:
            try:
                self.check(handshake=True)
                return
            except RuntimeError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.02)

    def stop(self):
        for child in self.children:
            try:
                if child.poll() is None:
                    child.terminate()
                    child.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired) as error:
                print(f"停止本次神 AI {child.pid} 失败：{error}；请手动检查该 PID", flush=True)

    def __exit__(self, *_):
        self.stop()
        for bridge in self.bridges:
            bridge.close()
        if self.gate:
            self.kernel32.CloseHandle(self.gate)
            self.gate = None
        for log in self.logs:
            log.close()
        # 强制终止后由 DLL 最多一秒心跳超时松键，不发送全局按键。


def launch(manifest: dict) -> None:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    try:
        with ExternalAIGroup(manifest) as group:
            print("固定 PID/2P 握手完成。观察 health.jsonl 的 actual_input；F10 或 Ctrl+C 停止。", flush=True)
            while not user32.GetAsyncKeyState(0x79) & 0x8000:
                group.check()
                time.sleep(0.1)
    except KeyboardInterrupt:
        pass
