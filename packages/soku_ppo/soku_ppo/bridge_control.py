from __future__ import annotations

import ctypes
import os
import struct
import threading
import time
from types import SimpleNamespace
from ctypes import wintypes

from soku_ai.live.shared_state import SharedMemoryClient
from .joint_actions import controller_input
from .foreground_restart import ForegroundMenuRestart


class BridgeControl:
    """战斗通过 PID 桥接控制 1P；菜单使用互斥前台窗口的实际确认键。"""

    def __init__(self, config: dict, pid: int) -> None:
        self.pid = int(pid)
        self.reason = "等待并行采样器启动"
        self.active = threading.Event()
        self.lock = threading.RLock()
        self.keyboard = SimpleNamespace(pressed_names=[])
        self.mapping = self.address = self.mutex = None
        self.protocol_valid = False
        self.client = SharedMemoryClient()
        self.kernel = self.client._kernel32
        self.kernel.GetTickCount.restype = wintypes.DWORD
        self.kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
        self.kernel.CreateMutexW.restype = wintypes.HANDLE
        self.user = ctypes.WinDLL("user32", use_last_error=True)
        self.user.GetAsyncKeyState.argtypes = [ctypes.c_int]
        self.user.GetAsyncKeyState.restype = ctypes.c_short
        self.sequence = 0
        self.expected = (0, 0, 0, 0, 0, 0)
        self.menu_hold_seconds = float(config["restart"]["hold_seconds"])
        self.external_opponent = config["environment"].get("opponent") in ("external_ai", "dummy")
        self.menu_restart = ForegroundMenuRestart(self.pid)
        self._heartbeat = time.monotonic()
        self.confirm_key = str(config["restart"]["confirm_key"]).upper()
        if config["restart"]["rules"]:
            raise ValueError("并行后台输入仅支持默认赛后 A 确认，请将 restart.rules 设为空列表")
        self.mutex = self.kernel.CreateMutexW(None, False, f"Local\\SokuPpo.Controller.v1.{pid}")
        if not self.mutex:
            raise ctypes.WinError(ctypes.get_last_error())
        if ctypes.get_last_error() == 183:
            self.kernel.CloseHandle(self.mutex)
            self.mutex = None
            raise RuntimeError(f"游戏 {pid} 已被其他并行控制器占用")
        try:
            self.mapping = self.kernel.OpenFileMappingW(0xF001F, False, f"Local\\SokuDataBridge.PPOControl.v1.{pid}")
            if not self.mapping:
                raise RuntimeError(f"游戏 {pid} 缺少后台输入通道：请构建、替换新版 PPO DLL 并重启游戏")
            self.address = self.kernel.MapViewOfFile(self.mapping, 0xF001F, 0, 0, 64)
            if not self.address:
                raise ctypes.WinError(ctypes.get_last_error())
            if struct.unpack("<4I", ctypes.string_at(self.address, 16)) != (0x53504331, 3, 64, pid):
                raise RuntimeError(
                    "PPO 键盘续局需要 v3：请从当前源码构建 SokuDataBridge.dll，"
                    "替换对应游戏目录的旧 DLL 并重启游戏"
                )
            self.protocol_valid = True
            # 上个进程异常退出可能留下奇数序号；取得独占锁后才允许恢复。
            ctypes.c_long.from_address(self.address + 16).value = 0
            self._write()
        except BaseException:
            self.close()
            raise

    @property
    def heartbeat(self) -> float:
        return self._heartbeat

    @heartbeat.setter
    def heartbeat(self, value: float) -> None:
        with self.lock:
            self._heartbeat = value
            self.poll_menu_restart()
            # 使用高位按下状态，四个 Worker 都能看到 F10，不消费全局按键边沿。
            if self.user.GetAsyncKeyState(0x79) & 0x8000:
                self.pause("F10 紧急停止并行训练")
            else:
                self._write()

    def _write(self) -> None:
        if not self.address or not self.protocol_valid:
            return
        h, v, a, b, c, d = self.expected
        raw = struct.pack("<4I2i2I", self.sequence, os.getpid(), self.kernel.GetTickCount(),
                          int(self.active.is_set()), h, v, a | b << 1 | c << 2 | d << 3, 0)
        guard = ctypes.c_uint32.from_address(self.address + 16)
        # 每个 PID 只有一个写者；对齐 DWORD 写入在 Windows/x86 上是原子的，仍保持奇写偶稳的 seqlock。
        guard.value = (guard.value + 1) & 0xFFFFFFFF
        ctypes.memmove(self.address + 20, raw, len(raw))
        guard.value = (guard.value + 1) & 0xFFFFFFFF

    def resume(self, pid: int) -> bool:
        with self.lock:
            if pid != self.pid:
                raise ValueError("禁止把环境重新绑定到其他游戏 PID")
            self.active.set()
            self.reason = ""
            self._write()
            return True

    def ready(self) -> bool:
        with self.lock:
            return self.address is not None and self.active.is_set()

    def receipt(self) -> dict:
        """读取 DLL 消费回执；写入共享内存成功并不等于游戏已经接收输入。"""
        with self.lock:
            if not self.address:
                raise RuntimeError("1P 输入通道已关闭")
            values = struct.unpack("<16I", ctypes.string_at(self.address, 64))
            age = (int(self.kernel.GetTickCount()) - values[15]) & 0xFFFFFFFF
            return {"owner": values[6], "applied_sequence": values[13],
                    "status": values[14], "bridge_age_ms": age}

    def focus_state(self) -> str:
        return "ready" if self.active.is_set() else "paused"

    def apply(self, raw_id: int, facing_right: bool) -> tuple[int, ...] | None:
        with self.lock:
            if not self.ready():
                return None
            # Joint144 使用屏幕绝对方向；这里不再执行面向相关的宏指令翻转。
            self.expected = controller_input(raw_id)
            self.sequence = (self.sequence + 1) & 0xFFFFFFFF
            self.keyboard.pressed_names = [name for name, state in zip(("横向", "纵向", "A", "B", "C", "D"), self.expected) if state]
            self._write()
            return self.expected

    def tap_event(self, name: str, pressed: bool) -> bool:
        with self.lock:
            if str(name).upper() != self.confirm_key:
                raise ValueError("并行环境仅支持赛后确认，不支持任意系统按键")
            if pressed and self.ready():
                return self.menu_restart.tap(self.confirm_key, self.menu_hold_seconds)
            if not pressed:
                self.menu_restart.release_key()
            return False

    def finish_menu_restart(self) -> None:
        self.menu_restart.finish()

    def poll_menu_restart(self) -> None:
        self.menu_restart.poll()

    def tap_select_confirm(self, player: int) -> bool:
        with self.lock:
            if not self.ready():
                return False
            if player == 1:
                return self.menu_restart.tap(self.confirm_key, self.menu_hold_seconds)
            if not self.external_opponent:
                return True
            return self.menu_restart.tap(self.menu_restart.player2_confirm(), self.menu_hold_seconds)

    def release_battle(self) -> None:
        with self.lock:
            self.expected = (0, 0, 0, 0, 0, 0)
            self.keyboard.pressed_names = []
            self.sequence = (self.sequence + 1) & 0xFFFFFFFF
            self._write()

    def release(self) -> None:
        with self.lock:
            self.menu_restart.release_key()
            self.release_battle()

    def pause(self, reason: str = "已暂停并行控制") -> None:
        with self.lock:
            self.active.clear()
            self.finish_menu_restart()
            self.reason = reason
            self.release()

    def close(self) -> None:
        with self.lock:
            self.pause("已停止并行控制")
            if self.address:
                self.kernel.UnmapViewOfFile(self.address)
            if self.mapping:
                self.kernel.CloseHandle(self.mapping)
            if self.mutex:
                self.kernel.CloseHandle(self.mutex)
            self.menu_restart.close()
            self.address = self.mapping = self.mutex = None
            self.protocol_valid = False
            self.client.close()
