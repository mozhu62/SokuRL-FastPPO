import ctypes as ct
import struct
from .state import InputDebug
from .native_input_client import NativeInputClient


class PlayerDebug(ct.Structure):
    _fields_ = [("available", ct.c_uint32), ("keys", ct.c_int32 * 8),
                ("bufferedKeys", ct.c_int32 * 8), ("bufferTimer", ct.c_int32)]
    _fields_ += [(key, ct.c_uint32) for key in
                ("movementCombination", "commandCombination", "commandBufferSize", "copiedCount")]
    _fields_ += [("commandBuffer", ct.c_uint16 * 32)]


class PlayerDebugV2(ct.Structure):
    _fields_ = PlayerDebug._fields_ + [(key, ct.c_int32) for key in
        ("untech", "realLimit", "kdAnimationFinished", "isBELocked", "effectiveWeather", "airborneMechanics")]
    _fields_ += [("gpShort", ct.c_int32 * 5)]


class DebugSlot(ct.Structure):
    _fields_ = [(key, ct.c_uint32) for key in
                ("guard", "serialLow", "serialHigh", "battleFrame", "currentRound")]
    _fields_ += [("players", PlayerDebug * 2)]


class DebugSlotV2(ct.Structure):
    _fields_ = DebugSlot._fields_[:-1] + [("players", PlayerDebugV2 * 2)]


class InputDebugClient:
    def __init__(self, pid):
        from soku_ai.live.shared_state import SharedMemoryClient
        self.owner = SharedMemoryClient()
        self.kernel = self.owner._kernel32
        self.pid = pid
        self.native = NativeInputClient(pid, self.kernel)
        self.address = self.mapping = None
        self.version = 0
        if ct.sizeof(PlayerDebug) != 152 or ct.sizeof(DebugSlot) != 324:
            raise RuntimeError("输入调试协议布局错误")

    def read_matching(self, payload, side=0):
        if self.address is None:
            for version in (2, 1):
                self.mapping = self.kernel.OpenFileMappingW(4, False, f"Local\\SokuDataBridge.InputDebug.v{version}.{self.pid}")
                if self.mapping:
                    self.version = version
                    break
            if not self.mapping:
                return InputDebug()
            self.slot_type = DebugSlotV2 if self.version == 2 else DebugSlot
            self.slot_bytes = ct.sizeof(self.slot_type)
            size = 24 + 128 * self.slot_bytes
            self.address = self.kernel.MapViewOfFile(self.mapping, 4, 0, 0, size)
            if not self.address:
                self.close()
                return InputDebug()
            if struct.unpack("<6I", ct.string_at(self.address, 24)) != (0x53494431, self.version, size, self.pid, 128, self.slot_bytes):
                self.close()
                raise RuntimeError("输入调试通道版本或 PID 不匹配")
        pointer = self.address + 24 + (int(payload.sampleSerial) % 128) * self.slot_bytes
        for _ in range(3):
            before = ct.c_uint32.from_address(pointer).value
            if before & 1:
                continue
            slot = self.slot_type.from_buffer_copy(ct.string_at(pointer, self.slot_bytes))
            if before != ct.c_uint32.from_address(pointer).value or before != slot.guard:
                continue
            if (slot.serialLow | slot.serialHigh << 32, slot.battleFrame, slot.currentRound) != (
                    int(payload.sampleSerial), int(payload.battleFrame), int(payload.currentRound)):
                return InputDebug()
            p = slot.players[side]
            if not p.available or p.copiedCount > 32:
                return InputDebug()
            extra = dict(runtime_available=True, untech=int(p.untech), real_limit=int(p.realLimit),
                         kd_finished=int(p.kdAnimationFinished), be_locked=bool(p.isBELocked),
                         effective_weather=int(p.effectiveWeather), airborne_mechanics=int(p.airborneMechanics),
                         gp_short=tuple(p.gpShort)) if self.version == 2 else {}
            return InputDebug(True, tuple(p.keys), tuple(p.bufferedKeys), ct.c_int8(p.bufferTimer).value,
                              tuple(p.commandBuffer[:p.copiedCount]), int(p.commandBufferSize),
                              int(p.movementCombination), int(p.commandCombination),
                              native=self.native.read_matching(payload, side), **extra)
        return InputDebug()

    def close(self):
        self.native.close()
        if self.address:
            self.kernel.UnmapViewOfFile(self.address)
        if self.mapping:
            self.kernel.CloseHandle(self.mapping)
        self.address = self.mapping = None
        self.owner.close()
