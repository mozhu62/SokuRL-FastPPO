from __future__ import annotations

import ctypes
import struct
import time

from soku_ai.live.shared_state import SharedMemoryClient, StatePayload, FILE_MAP_READ
from .combat_protocol import CombatEvidence, decode_evidence
from soku_iql.live.frame_stream import LiveFrameClient
from soku_iql.live.resource_state import matches

HEADER = struct.Struct("<8I")
PAYLOAD_BYTES = ctypes.sizeof(StatePayload)
COMBAT_BYTES = ctypes.sizeof(CombatEvidence)
SLOT_BYTES = 8 + PAYLOAD_BYTES + COMBAT_BYTES
CAPACITY = 128


class FrameStream:
    def __init__(self, pid: int | None = None) -> None:
        self.discovery = SharedMemoryClient()
        self.kernel = self.discovery._kernel32
        self.kernel.GetTickCount64.restype = ctypes.c_uint64
        self.mapping = None
        self.address = None
        self.target_pid = int(pid or 0)
        self.pid = self.target_pid
        self.cursor = 0
        self.dropped = 0
        self.resources = None
        self.resource_cache = {}
        self.resource_cursor = 0
        self.resource_generation = None
        self.resource_retries = set()
        self.initializing_since = None

    def tick_ms(self) -> int:
        return int(self.kernel.GetTickCount64())

    def _read_matching_resources(self, payload):
        """从 128 帧原子队列读取同帧资源，避免四环境积压时越过四帧旁路历史。"""
        header = self.resources._header()
        if header is None:
            return None
        latest = int(header.latestSerial)
        if self.resource_generation != int(header.generation) or latest < self.resource_cursor:
            self.resource_cache.clear()
            self.resource_retries.clear()
            self.resource_cursor = 0
            self.resource_generation = int(header.generation)
        first = max(self.resource_cursor + 1, latest - CAPACITY + 1)
        # 同一资源槽只解码一次，避免积压128帧时反复执行128次全环扫描。
        self.resource_retries = {serial for serial in self.resource_retries if latest - CAPACITY < serial <= latest}
        for serial in sorted(self.resource_retries | set(range(first, latest + 1))):
            captured = self.resources._slot(serial)
            if captured is not None:
                resource = captured.resources
                self.resource_cache[int(resource.sampleSerial)] = resource
                self.resource_retries.discard(serial)
            else:
                # 槽位正在写入时留待下一次重读，不能推进游标后永久漏掉资源帧。
                self.resource_retries.add(serial)
        self.resource_cursor = latest
        while len(self.resource_cache) > CAPACITY:
            self.resource_cache.pop(next(iter(self.resource_cache)))
        candidate = self.resource_cache.get(int(payload.sampleSerial))
        return candidate if candidate is not None and matches(candidate, payload) else None

    def connect(self) -> bool:
        if self.address is not None:
            return True
        # 多实例不能通过全局发现槽选游戏，否则可能读到其他环境的 PID。
        if self.target_pid:
            self.pid = self.target_pid
        else:
            snapshot = self.discovery.read()
            if snapshot is None or not snapshot.payload.initialized:
                return False
            self.pid = int(snapshot.payload.gameProcessId)
        self.mapping = self.kernel.OpenFileMappingW(FILE_MAP_READ, False, f"Local\\SokuDataBridge.PPO.v3.{self.pid}")
        if not self.mapping:
            self.mapping = None
            legacy = self.kernel.OpenFileMappingW(FILE_MAP_READ, False, f"Local\\SokuDataBridge.PPO.v2.{self.pid}")
            if legacy:
                self.kernel.CloseHandle(legacy)
                raise RuntimeError("检测到旧PPO v2 DLL；萃香规则和伤害来源需要重新构建并替换PPO v3 DLL，然后重启游戏")
            return False
        # DLL 先创建映射，最后才发布 magic；先读头，避免把尚未初始化的零值判成旧协议。
        header_address = self.kernel.MapViewOfFile(self.mapping, FILE_MAP_READ, 0, 0, HEADER.size)
        if not header_address:
            self.close()
            raise RuntimeError("PPO 帧队列协议头映射失败")
        try:
            fields = HEADER.unpack(ctypes.string_at(header_address, HEADER.size))
        finally:
            self.kernel.UnmapViewOfFile(header_address)
        if fields[0] == 0:
            self.initializing_since = self.initializing_since or time.monotonic()
            self.close()
            if time.monotonic() - self.initializing_since > 10:
                raise RuntimeError(f"PID {self.pid} 的 PPO 帧队列初始化超过 10 秒，协议头={fields}；请检查游戏内 DLL 启动日志")
            return False
        self.initializing_since = None
        expected = (0x53505031, 3, PAYLOAD_BYTES, CAPACITY, SLOT_BYTES, self.pid)
        if fields[:6] != expected:
            labels = ("magic", "version", "payloadBytes", "capacity", "slotBytes", "processId")
            differences = "; ".join(f"{name}: DLL={actual}, Python={wanted}"
                                    for name, actual, wanted in zip(labels, fields, expected) if actual != wanted)
            self.close()
            raise RuntimeError(f"PID {self.pid} 的 PPO 帧队列协议不匹配：{differences}")
        self.address = self.kernel.MapViewOfFile(self.mapping, FILE_MAP_READ, 0, 0, HEADER.size + CAPACITY * SLOT_BYTES)
        if not self.address:
            self.close()
            raise RuntimeError("PPO 帧队列完整映射失败，协议头已匹配")
        self.cursor = max(0, fields[6] - 1)
        self.resources = LiveFrameClient()
        if not self.resources._connect(self.pid):
            self.close()
            raise RuntimeError("IQL 架构需要同帧技能资源通道，请更新并重启 SokuDataBridge DLL")
        return True

    def latest_serial(self) -> int:
        return ctypes.c_uint32.from_address(self.address + 24).value if self.address else 0

    def read(self, *, require_resources: bool = True) -> tuple[list[tuple[int, StatePayload, bytes]], int]:
        if not self.connect():
            return [], 0
        latest = self.latest_serial()
        dropped = 0
        if latest < self.cursor:
            self.cursor = max(0, latest - 1)
            dropped += 1
        first = max(self.cursor + 1, latest - CAPACITY + 1)
        dropped += max(0, first - self.cursor - 1)
        frames = []
        for serial in range(first, latest + 1):
            address = self.address + HEADER.size + ((serial - 1) % CAPACITY) * SLOT_BYTES
            copied = None
            for _ in range(3):
                before = ctypes.c_uint32.from_address(address).value
                if before & 1:
                    continue
                raw = ctypes.string_at(address, SLOT_BYTES)
                after = ctypes.c_uint32.from_address(address).value
                if before == after and not after & 1 and struct.unpack_from("<I", raw, 4)[0] == serial:
                    copied = raw[8:]
                    break
            if copied is None:
                dropped += 1
            else:
                base = copied[:PAYLOAD_BYTES]
                payload = StatePayload.from_buffer_copy(base)
                if int(payload.gameProcessId) != self.pid:
                    raise RuntimeError("PPO 帧队列的游戏 PID 与绑定环境不同")
                payload.combat = decode_evidence(copied[PAYLOAD_BYTES:], payload)
                payload.resources_frame = self._read_matching_resources(payload) if require_resources else None
                if require_resources and payload.resources_frame is None:
                    # 资源通道只保留最近四帧；批量读取到更旧状态时只跳过该帧。
                    # 这不是状态环覆盖，后续最新同帧状态仍可形成真实的可变时长转移。
                    continue
                # 原始帧录像仍沿用旧基础协议；扩展事件单独写入事件日志。
                frames.append((serial, payload, base))
        self.cursor = latest
        self.dropped += dropped
        return frames, dropped

    def close(self) -> None:
        if self.address:
            self.kernel.UnmapViewOfFile(self.address)
        if self.mapping:
            self.kernel.CloseHandle(self.mapping)
        if self.resources:
            self.resources.close()
            self.resources = None
        self.address = self.mapping = None
        self.discovery.close()
        self.cursor = 0
        self.resource_cache.clear()
        self.resource_cursor = 0
        self.resource_generation = None
        self.resource_retries.clear()
