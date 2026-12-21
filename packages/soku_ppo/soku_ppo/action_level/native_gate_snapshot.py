"""读取同一次原生输入调用的完整快照；不把异步帧末字段拼成调用点。"""
import ctypes as ct
from dataclasses import asdict
import math
import struct

from .native_rules import NativeInputState, resolve_reimu_input
from .native_float import distance_at_input


class LockQuery(ct.Structure):
    _fields_ = [("target", ct.c_int32), ("value", ct.c_int32)]


class Snapshot(ct.Structure):
    _fields_ = [(k, ct.c_uint32) for k in ("available", "captureCount", "identity", "entrySequence", "returnSequence",
        "entryActionSerial", "returnActionSerial", "errors", "observerCapabilities")]
    _fields_ += [(k, ct.c_int32) for k in ("action", "block", "actionFrame", "actionLock", "moveLock", "flags", "collision", "facing")]
    _fields_ += [("keys", ct.c_int32*8), ("bufferedKeys", ct.c_int32*8), ("keyUp", ct.c_int32*6)]
    _fields_ += [("movement", ct.c_uint32), ("command", ct.c_uint32)]
    _fields_ += [(k, ct.c_int32) for k in ("bufferTimer", "grounded", "airDashCount", "effectiveWeather", "maxSpirit", "beLocked", "spirit",
        "reimu8ba", "confusion", "stopwatch", "hitstop", "opponentTimeStop")]
    _fields_ += [("effectiveLevels", ct.c_int32*12), ("cancels", ct.c_int32*4), ("closeADistanceBits", ct.c_uint32*2)]
    _fields_ += [(k, ct.c_uint32) for k in ("xBits", "opponentXBits", "yBits", "speedYBits", "fpuControl", "selectedCount")]
    _fields_ += [("selected", ct.c_uint32*8), ("lockCount", ct.c_uint32), ("locks", LockQuery*64)]
    _fields_ += [(k, ct.c_uint32) for k in ("actualAction", "actualBlock", "actualFrame")]
    _fields_ += [("tableCount", ct.c_uint32), ("tableLocks", LockQuery*96)]


class DispatchSnapshot(ct.Structure):
    _fields_ = [(k,ct.c_uint32) for k in ("available","captureCount","identity","returned","errors")]
    _fields_ += [(k,ct.c_int32) for k in ("action","hitstop","opponentTimeStop","bufferTimer")]
    _fields_ += [("handlerAddress",ct.c_uint32),("handlerCalls",ct.c_uint32),
                ("afterAction",ct.c_int32),("afterBufferTimer",ct.c_int32)]
    _fields_ += [("bufferedKeys",ct.c_int32*8),("keyUp",ct.c_int32*6),
                 ("afterBufferedKeys",ct.c_int32*8),("afterKeyUp",ct.c_int32*6)]
    _fields_ += [(k,ct.c_uint32) for k in ("actionFrame","afterActionFrame","observerCapabilities")]


class Slot(ct.Structure):
    _fields_ = [(k, ct.c_uint32) for k in ("guard", "serialLow", "serialHigh", "battleFrame", "currentRound")]
    _fields_ += [("players", Snapshot*2)]
    _fields_ += [("dispatch", DispatchSnapshot*2)]


class _LockTable(dict):
    def __init__(self, values):
        super().__init__(values)
        self.reads = []

    def __getitem__(self, key):
        self.reads.append(key)
        return super().__getitem__(key)


def compare_dispatch_snapshot(s, body):
    report = dict(scope="OUTER_DISPATCH_GUARD_AND_BODY_LINK_ONLY",source_action=s.action,
                  hitstop=s.hitstop,opponent_time_stop=s.opponentTimeStop,actual_handler_calls=s.handlerCalls)
    def unknown(reason):
        return dict(report,status="UNKNOWN",reason=reason)
    if not s.captureCount and s.observerCapabilities & 32:
        return dict(report,status="DISPATCH_MISMATCH" if body.captureCount else "NO_DISPATCH_CALL",
                    differences=["输入函数在外层分发之外被调用"] if body.captureCount else [])
    if not s.available or not s.captureCount:
        return unknown("没有外层分发入口快照")
    if s.captureCount!=1 or s.errors or not s.returned:
        return unknown("外层多次调用、读取失败或缺少正常返回")
    if (not -32768<=s.hitstop<=32767 or not -32768<=s.opponentTimeStop<=32767
            or not -128<=s.bufferTimer<=127):
        return unknown("外层计数超出原生字段范围")
    if not s.observerCapabilities & 32 or s.handlerAddress!=0x4AE670:
        return unknown("外层入口未核验或实际虚表输入函数不在当前还原范围")
    blocked = s.hitstop!=0 or s.opponentTimeStop!=0
    expected = 0 if blocked else 1
    report.update(expected_handler_calls=expected,blocked=blocked)
    differences=[]
    if s.handlerCalls!=expected:
        differences.append("实际输入函数调用次数与外层门禁不符")
    if body.captureCount!=s.handlerCalls:
        differences.append("该帧存在外层分发之外或未配对的输入调用")
    if s.handlerCalls and body.identity!=s.identity:
        differences.append("内外层角色身份不一致")
    if blocked:
        # 463CEB/463CFF直接返回，不应修改动作、计时或普通键缓存。
        for name,before,after in (("action",s.action,s.afterAction),("action_frame",s.actionFrame,s.afterActionFrame),
                ("buffer_timer",s.bufferTimer,s.afterBufferTimer),("buffered_keys",tuple(s.bufferedKeys),tuple(s.afterBufferedKeys)),
                ("key_up",tuple(s.keyUp),tuple(s.afterKeyUp))):
            if before!=after:
                differences.append(name+"在阻断分支发生变化")
    elif ct.c_int16(s.action).value>=150 and body.available:
        # 此范围不调用普通方向或空中受身，前后状态之间没有子函数副作用。
        clear = ct.c_int16(s.action).value<300 and s.bufferTimer<7
        expected_timer = 0 if clear else s.bufferTimer
        expected_buffer = (0,)*8 if clear else tuple(s.bufferedKeys)
        # 46CAC0只清普通缓存与timer，不清keyUp；短按松键仍可独立触发普通技。
        expected_up = tuple(s.keyUp)
        if (body.bufferTimer,tuple(body.bufferedKeys),tuple(body.keyUp))!=(expected_timer,expected_buffer,expected_up):
            differences.append("外层进入角色输入前的缓存清理结果不符")
        report["buffer_check"]="NATIVE_SIGNED_TIMER_RULE"
    elif not blocked:
        report["buffer_check"]="REQUIRES_BASIC_OR_AIRTECH_SUBCALL_STATE"
    return dict(report,status="DISPATCH_MISMATCH" if differences else "DISPATCH_MATCH",differences=differences)


def compare_snapshot(snapshot):
    s = snapshot
    report = dict(scope="NATIVE_HANDLE_INPUTS_SELECTION_ONLY", entry_sequence=s.entrySequence,
                  return_sequence=s.returnSequence, source_action=s.action, source_frame=s.actionFrame,
                  actual_action=s.actualAction, selected=list(s.selected[:min(s.selectedCount,8)]))

    def unknown(reason):
        return dict(report, status="UNKNOWN", reason=reason)

    if not s.available or not s.captureCount:
        return unknown("没有完整的handleInputs入口快照")
    if s.captureCount != 1:
        return unknown("同帧存在多次入口，当前通道只保存最后一次，不能当整帧已覆盖")
    if s.errors or s.lockCount > 64 or s.selectedCount > 8 or s.tableCount > 96:
        return unknown("快照读取失败或有界记录溢出")
    if not s.returnSequence > s.entrySequence:
        return unknown("没有与入口配对的正常返回")
    locks = _LockTable({q.target:q.value for q in s.tableLocks[:s.tableCount]})
    for query in s.locks[:s.lockCount]:
        if query.target in locks and locks[query.target] != query.value:
            return unknown("入口表值与自然查询不一致，不能折叠为同一时刻的锁表")
        locks[query.target] = query.value
    x, opponent_x, y, speed_y = (struct.unpack("<f", struct.pack("<I", value))[0]
        for value in (s.xBits, s.opponentXBits, s.yBits, s.speedYBits))
    threshold = struct.unpack("<d", struct.pack("<2I", *s.closeADistanceBits))[0]
    if not all(math.isfinite(v) for v in (x, opponent_x, y, speed_y, threshold)):
        return unknown("非有限坐标或阈值，未作为有效对局状态核验")
    try:
        delta = distance_at_input(x, opponent_x, s.fpuControl)
    except ValueError as error:
        return unknown(str(error))
    state = NativeInputState(action=ct.c_int16(s.action).value, action_lock=s.actionLock, frame_flags=s.flags,
        collision=s.collision, facing=s.facing, horizontal=s.keys[0], vertical=s.keys[1], d=s.keys[5],
        movement=s.movement, target_move_locks=locks, action_block=ct.c_int16(s.block).value, air_dash_count=s.airDashCount,
        y=y, speed_y=speed_y, effective_weather=s.effectiveWeather, max_spirit=s.maxSpirit,
        border_escape_locked=bool(s.beLocked), a=s.keys[2], b=s.keys[3], c=s.keys[4],
        key_up_counts=tuple(s.keyUp), buffered_keys=tuple(s.bufferedKeys), current_spirit=s.spirit,
        grounded=bool(s.grounded), distance_x=delta, close_a_distance=threshold, command=s.command,
        effective_skill_levels=tuple(s.effectiveLevels), skill_cancels_used=tuple(s.cancels),
        reimu_8ba=s.reimu8ba, confusion_524=s.confusion, stopwatch_84c=s.stopwatch,
        e=s.keys[6], f=s.keys[7], source_move_lock=s.moveLock, position_x=x, opponent_x=opponent_x)
    locks.reads.clear()
    decision = resolve_reimu_input(state)
    report.update(predicted=asdict(decision), modeled_lock_targets=list(locks.reads))
    if locks.reads and not s.observerCapabilities & 2:
        return unknown("参考路径读取了目标锁，但自然getMoveLock入口未能核验")
    if decision.status not in ("ACCEPT", "REJECT"):
        return unknown(decision.reason)
    expected = [decision.action] if decision.status == "ACCEPT" else []
    selected = report["selected"]
    report["status"] = ("SELECTION_MATCH" if expected == selected else
                        "SELECTION_MATCH_EXTRA_APPLICATIONS" if expected and selected and expected[0] == selected[0]
                        else "SELECTION_MISMATCH")
    # 选择目标与初始化后的实际动作分开，不将内部多次应用或目标未进入算Executor成功。
    report["application_status"] = ("EXTRA_APPLICATIONS" if len(selected) > 1 else
        "TARGET_REMAINED_CURRENT" if selected and s.actualAction == selected[0] else
        "TARGET_NOT_CURRENT" if selected else "NO_NEW_ACTION" if s.actualAction == s.action else "UNOBSERVED_ACTION_CHANGE")
    return report


class NativeGateClient:
    def __init__(self, pid):
        from soku_ai.live.shared_state import SharedMemoryClient
        self.owner = SharedMemoryClient()
        self.kernel = self.owner._kernel32
        self.pid, self.mapping, self.address = pid, None, None
        if (ct.sizeof(Snapshot),ct.sizeof(DispatchSnapshot),ct.sizeof(Slot)) != (1640,176,3652):
            raise RuntimeError("原生Gate快照布局不匹配")

    def read_matching(self, payload, side=0):
        record = self.read_frame(payload,side)
        return record[0] if record is not None else None

    def read_frame(self, payload, side=0):
        if side not in (0,1):
            raise ValueError("仅支持双方玩家快照")
        if self.address is None:
            self.mapping = self.kernel.OpenFileMappingW(4, False, f"Local\\SokuDataBridge.NativeGate.v2.{self.pid}")
            if not self.mapping:
                return None
            size = 24+128*ct.sizeof(Slot)
            self.address = self.kernel.MapViewOfFile(self.mapping, 4, 0, 0, size)
            if not self.address:
                self.close()
                return None
            if struct.unpack("<6I", ct.string_at(self.address,24)) != (0x53474F31,2,size,self.pid,128,ct.sizeof(Slot)):
                self.close()
                raise RuntimeError("原生Gate快照PID或协议布局不匹配")
        pointer = self.address+24+(int(payload.sampleSerial)%128)*ct.sizeof(Slot)
        for _ in range(3):
            before = ct.c_uint32.from_address(pointer).value
            if before & 1:
                continue
            header = struct.unpack("<5I", ct.string_at(pointer,20))
            copy = Snapshot.from_buffer_copy(ct.string_at(pointer+20+side*ct.sizeof(Snapshot),ct.sizeof(Snapshot)))
            dispatch = DispatchSnapshot.from_buffer_copy(ct.string_at(pointer+Slot.dispatch.offset+side*ct.sizeof(DispatchSnapshot),ct.sizeof(DispatchSnapshot)))
            if before != header[0] or before != ct.c_uint32.from_address(pointer).value:
                continue
            if (header[1] | header[2]<<32,header[3],header[4]) != (int(payload.sampleSerial),int(payload.battleFrame),int(payload.currentRound)):
                return None
            return copy,dispatch
        return None

    def close(self):
        if self.address:
            self.kernel.UnmapViewOfFile(self.address)
        if self.mapping:
            self.kernel.CloseHandle(self.mapping)
        self.mapping = self.address = None
        self.owner.close()
