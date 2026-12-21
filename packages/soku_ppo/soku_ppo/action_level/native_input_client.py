import ctypes as ct
import struct
from .native_evidence import NativeEvidence, NativeEvent


class Event(ct.Structure):
    _fields_ = [(name, ct.c_uint32) for name in
        ("sequence", "kind", "actionSerial", "sourceAction", "targetAction", "block", "pose", "command", "movement")]
    _fields_ += [(name, ct.c_int32) for name in ("bufferTimer", "horizontal", "vertical")]
    _fields_ += [(name, ct.c_uint32) for name in ("buttons", "presses", "bufferedButtons", "objectAction")]
    _fields_ += [("extraCount", ct.c_int32), ("extra", ct.c_uint32 * 4)]
    _fields_ += [(name, ct.c_uint32) for name in ("caller", "created", "actionFrame")]


class Player(ct.Structure):
    _fields_ = [(name, ct.c_uint32) for name in
        ("available", "observerAvailable", "identity", "actionSerial", "eventSequence", "eventCount")]
    _fields_ += [("keys", ct.c_int32 * 8), ("keyUp", ct.c_int32 * 6), ("bufferedKeys", ct.c_int32 * 8)]
    _fields_ += [(name, ct.c_int32) for name in
        ("bufferTimer", "grounded", "airborneMechanics", "reimu8ba", "confusion", "opponentTimeStop")]
    _fields_ += [("events", Event * 64)]


class Slot(ct.Structure):
    _fields_ = [(name, ct.c_uint32) for name in
        ("guard", "serialLow", "serialHigh", "battleFrame", "currentRound")]
    _fields_ += [("players", Player * 2)]


CONDITION_FIELDS = (("conditions_valid", "conditionsValid", ct.c_uint32), ("flags", "flags", ct.c_uint32))
CONDITION_FIELDS += tuple((python, native, ct.c_int32) for python, native in (
    ("move_lock", "moveLock"), ("action_lock", "actionLock"), ("collision", "collision"),
    ("spirit", "spirit"), ("facing", "facing"), ("grounded", "grounded"), ("airborne_mechanics", "airborneMechanics"),
    ("untech", "untech"), ("real_limit", "realLimit"), ("opponent_time_stop", "opponentTimeStop"),
    ("hitstop", "hitstop"), ("flight_counter", "flightCounter"), ("confusion", "confusion"), ("target_move_lock", "targetMoveLock")))
CONDITION_FIELDS += (("released_buttons", "releasedButtons", ct.c_uint32),)


class EventV2(ct.Structure):
    _fields_ = Event._fields_ + [(native, kind) for _, native, kind in CONDITION_FIELDS]


class PlayerV2(ct.Structure):
    _fields_ = Player._fields_[:-1] + [("events", EventV2 * 128)]


class SlotV2(ct.Structure):
    _fields_ = Slot._fields_[:-1] + [("players", PlayerV2 * 2)]


class EventV3(ct.Structure):
    _fields_ = EventV2._fields_ + [("stopwatch", ct.c_int32), ("ownTimeStop", ct.c_int32)]


class PlayerV3(ct.Structure):
    _fields_ = PlayerV2._fields_[:-1] + [("stopwatch", ct.c_int32), ("ownTimeStop", ct.c_int32),
                                       ("inputType", ct.c_int32), ("opponentInputType", ct.c_int32),
                                       ("closeADistanceBits", ct.c_uint32 * 2),
                                       ("parserCodes", (ct.c_uint8 * 16) * 2),
                                       ("events", EventV3 * 128)]


class SlotV3(ct.Structure):
    _fields_ = Slot._fields_[:-1] + [("players", PlayerV3 * 2)]


class NativeInputClient:
    def __init__(self, pid, kernel):
        self.pid, self.kernel = pid, kernel
        self.address = self.mapping = None
        self.events_cache = {}
        self.version = 0
        if (ct.sizeof(Event), ct.sizeof(Player), ct.sizeof(Slot)) != (96, 6280, 12580):
            raise RuntimeError("原生输入旁路布局错误")
        if (ct.sizeof(EventV2), ct.sizeof(PlayerV2), ct.sizeof(SlotV2)) != (164, 21128, 42276):
            raise RuntimeError("原生调用点条件旁路布局错误")
        if (ct.sizeof(EventV3), ct.sizeof(PlayerV3), ct.sizeof(SlotV3)) != (172, 22208, 44436):
            raise RuntimeError("原生输入门禁v3旁路布局错误")

    def read_matching(self, payload, side):
        if self.address is None:
            for version in (3, 2, 1):
                self.mapping = self.kernel.OpenFileMappingW(4, False, f"Local\\SokuDataBridge.NativeInput.v{version}.{self.pid}")
                if self.mapping:
                    self.version = version
                    break
            if not self.mapping:
                return NativeEvidence()
            self.slot_type, self.player_type, self.event_capacity = {
                3: (SlotV3, PlayerV3, 128), 2: (SlotV2, PlayerV2, 128), 1: (Slot, Player, 64)}[self.version]
            self.slot_bytes = ct.sizeof(self.slot_type)
            slot_bytes = self.slot_bytes
            size = 24 + 128 * slot_bytes
            self.address = self.kernel.MapViewOfFile(self.mapping, 4, 0, 0, size)
            if not self.address:
                self.close()
                return NativeEvidence()
            if struct.unpack("<6I", ct.string_at(self.address, 24)) != (0x534E4931, self.version, size, self.pid, 128, slot_bytes):
                self.close()
                raise RuntimeError("原生输入旁路版本或 PID 不匹配")
        pointer = self.address + 24 + int(payload.sampleSerial) % 128 * self.slot_bytes
        for _ in range(3):
            before = ct.c_uint32.from_address(pointer).value
            if before & 1:
                continue
            # 只复制目标侧，避免每帧为对手重复构造事件对象。
            header = struct.unpack("<5I", ct.string_at(pointer, 20))
            p = self.player_type.from_buffer_copy(ct.string_at(pointer+20+side*ct.sizeof(self.player_type), ct.sizeof(self.player_type)))
            if before != ct.c_uint32.from_address(pointer).value or before != header[0]:
                continue
            if (header[1] | header[2] << 32, header[3], header[4]) != (
                    int(payload.sampleSerial), int(payload.battleFrame), int(payload.currentRound)):
                return NativeEvidence()
            if not p.available or p.eventCount > self.event_capacity or p.eventCount > p.eventSequence:
                return NativeEvidence()
            events = []
            cached_identity, cached_events = self.events_cache.get(side, (0, {}))
            cached_events = cached_events if cached_identity == p.identity else {}
            for seq in range(p.eventSequence-p.eventCount+1, p.eventSequence+1):
                if seq in cached_events:
                    events.append(cached_events[seq])
                    continue
                e = p.events[(seq-1) % self.event_capacity]
                if e.sequence != seq:
                    return NativeEvidence()
                extra = {python: int(getattr(e, native)) for python, native, _ in CONDITION_FIELDS} if self.version >= 2 else {}
                if self.version >= 3:
                    extra.update(stopwatch=int(e.stopwatch), own_time_stop=int(e.ownTimeStop))
                if extra and e.kind == 6:
                    # 原生比较使用有符号AX；旧v2发布的是同一低16位，读取时统一还原。
                    extra["target_move_lock"] = ct.c_int16(extra["target_move_lock"]).value
                if extra:
                    extra["conditions_valid"] = bool(extra["conditions_valid"])
                events.append(NativeEvent(e.sequence, e.kind, e.actionSerial, e.sourceAction,
                    e.targetAction, e.block, e.pose, e.command, e.movement, ct.c_int8(e.bufferTimer).value,
                    e.horizontal, e.vertical, e.buttons, e.presses, e.bufferedButtons,
                    e.objectAction, e.extraCount, tuple(e.extra), e.caller, e.created, e.actionFrame, **extra))
            self.events_cache[side] = (p.identity, {e.sequence: e for e in events})
            return NativeEvidence(True, bool(p.observerAvailable & 1), p.identity, p.actionSerial,
                p.eventSequence, tuple(p.keys), tuple(p.keyUp), tuple(p.bufferedKeys), ct.c_int8(p.bufferTimer).value,
                p.grounded, p.airborneMechanics, p.reimu8ba, p.confusion, p.opponentTimeStop, tuple(events),
                self.version, int(p.observerAvailable),
                int(p.stopwatch) if self.version >= 3 else -1,
                int(p.ownTimeStop) if self.version >= 3 else -1,
                int(p.inputType) if self.version >= 3 else -1,
                int(p.opponentInputType) if self.version >= 3 else -1,
                struct.unpack("<d", struct.pack("<2I", *p.closeADistanceBits))[0] if self.version >= 3 else None,
                tuple(tuple(row[:15]) for row in p.parserCodes) if self.version >= 3 else ())
        return NativeEvidence()

    def close(self):
        if self.address:
            self.kernel.UnmapViewOfFile(self.address)
        if self.mapping:
            self.kernel.CloseHandle(self.mapping)
        self.address = self.mapping = None
        self.events_cache.clear()
