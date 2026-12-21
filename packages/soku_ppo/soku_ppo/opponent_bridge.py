from __future__ import annotations

import ctypes
import os
import struct
import time
from ctypes import wintypes


class SnapshotBusyError(RuntimeError):
    """序锁暂时被写入者占用；不代表身份变化或心跳已经失联。"""


class OpponentBridge:
    """只读对手通道；不能创建空映射来伪造 DLL 握手。"""

    def __init__(self, pid: int):
        self.pid, self.handle, self.address = pid, None, None
        self.api = ctypes.WinDLL("kernel32", use_last_error=True)
        self.api.OpenFileMappingW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
        self.api.OpenFileMappingW.restype = wintypes.HANDLE
        self.api.MapViewOfFile.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_size_t]
        self.api.MapViewOfFile.restype = ctypes.c_void_p
        self.api.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
        self.api.CloseHandle.argtypes = [wintypes.HANDLE]
        self.api.GetTickCount.restype = wintypes.DWORD
        self.handle = self.api.OpenFileMappingW(0xF001F, False, f"Local\\SokuDataBridge.OpponentControl.v1.{pid}")
        if not self.handle:
            raise RuntimeError(f"游戏 {pid} 缺少 OpponentControl v1，请安装重新构建的 DLL")
        try:
            self.address = self.api.MapViewOfFile(self.handle, 0xF001F, 0, 0, 128)
            if not self.address:
                raise ctypes.WinError(ctypes.get_last_error())
            header = struct.unpack("<8I", ctypes.string_at(self.address, 32))
            if header[:4] != (0x534F5031, 1, 128, pid) or header[6:] != (0x110A, 2):
                raise RuntimeError("对手协议、游戏版本或控制位置不匹配")
            self.identity = header
            self.sequence = 0
        except BaseException:
            self.close()
            raise

    def snapshot(self) -> dict:
        started = time.monotonic()
        deadline = started + 0.05
        retries = 0
        while True:
            before = struct.unpack("<I", ctypes.string_at(self.address + 64, 4))[0]
            command_guard = struct.unpack("<I", ctypes.string_at(self.address + 32, 4))[0]
            fields = None
            if not (before | command_guard) & 1:
                raw = ctypes.string_at(self.address, 128)
                after = struct.unpack("<I", ctypes.string_at(self.address + 64, 4))[0]
                command_after = struct.unpack("<I", ctypes.string_at(self.address + 32, 4))[0]
                copied = struct.unpack("<24I8i", raw)
                if before == after == copied[16] and command_guard == command_after == copied[8]:
                    fields = copied
            if fields is None:
                retries += 1
                if time.monotonic() >= deadline:
                    raise SnapshotBusyError(
                        f"游戏 {self.pid} 对手通道连续不一致：50ms 内无法取得一致快照，"
                        f"重试={retries} commandGuard={command_guard} receiptGuard={before}"
                    )
                # 写入线程可能恰在奇数保护期被调度出去；空转会把一次竞争误判为失联。
                time.sleep(min(0.001, max(0, deadline - time.monotonic())))
                continue
            if tuple(fields[:8]) != self.identity:
                raise RuntimeError("游戏桥接身份发生变化，拒绝重新绑定")
            now = self.api.GetTickCount()
            return {"game_pid": self.pid, "sender_pid": fields[10], "sequence": fields[9],
                    "enabled": fields[12], "heartbeat_age_ms": (now - fields[11]) & 0xFFFFFFFF,
                    "applied_sequence": fields[17], "accepted_sender": fields[18], "status": fields[19],
                    "bridge_age_ms": (now - fields[20]) & 0xFFFFFFFF,
                    "scene": fields[21], "battle_mode": fields[22], "battle_submode": fields[23],
                    "actual_input": list(fields[24:]), "snapshot_retries": retries,
                    "snapshot_read_ms": (time.monotonic() - started) * 1000}

    def send(self, *, horizontal: int = 0, vertical: int = 0, buttons: int = 0, enabled: bool = True,
             menu: bool = False) -> None:
        """向指定 PID 的 2P 通道发送逻辑输入，也供启动器完成角色选择。"""
        if horizontal not in (-1, 0, 1) or vertical not in (-1, 0, 1) or not 0 <= buttons <= 63:
            raise ValueError("对手桥接输入超出协议范围")
        self.sequence = (self.sequence + 1) & 0xFFFFFFFF
        guard = ctypes.c_uint32.from_address(self.address + 32)
        guard.value = (guard.value + 1) & 0xFFFFFFFF
        command = struct.pack(
            "<4I2iI", self.sequence, os.getpid(), self.api.GetTickCount(), (2 if menu else 1) if enabled else 0,
            horizontal, vertical, buttons,
        )
        ctypes.memmove(self.address + 36, command, len(command))
        guard.value = (guard.value + 1) & 0xFFFFFFFF

    def health(self, sender_pid: int, *, handshake: bool = False, muted: bool = False,
               state: dict | None = None) -> dict:
        state = self.snapshot() if state is None else state
        if state["heartbeat_age_ms"] > 1000 or state["bridge_age_ms"] > 1000:
            raise RuntimeError(f"游戏 {self.pid} 神 AI 或 DLL 心跳失联：{state}")
        if state["sender_pid"] != sender_pid:
            raise RuntimeError(f"游戏 {self.pid} 神 AI 发送者不匹配")
        if (state["battle_mode"], state["battle_submode"]) != (3, 1) or state["status"] == 3:
            raise RuntimeError(f"游戏 {self.pid} 模式或输入源不兼容：{state}")
        if muted and state["enabled"]:
            raise RuntimeError(f"游戏 {self.pid} 神 AI 静默握手期间意外启用了输出")
        if handshake and not muted and (state["status"] != 1 or state["accepted_sender"] != sender_pid or not state["applied_sequence"]):
            raise RuntimeError(f"游戏 {self.pid} 神 AI 尚未完成有效握手")
        if state["status"] == 1 and state["accepted_sender"] != sender_pid:
            raise RuntimeError(f"游戏 {self.pid} DLL 接收了其他发送者")
        return state

    def close(self):
        if self.address:
            self.api.UnmapViewOfFile(self.address)
            self.address = None
        if self.handle:
            self.api.CloseHandle(self.handle)
            self.handle = None
