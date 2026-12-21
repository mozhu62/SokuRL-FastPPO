"""高跳和结界的只读分支；按原生方向/优先级返回实际目标动作。"""
from .state import NativeDecision, NativeInputState
from .ground_dash import _contact_allowed


def handle_high_jump_input(s: NativeInputState):
    relative = s.horizontal * s.facing
    candidates = [(208, 0x4, relative == 0), (209, 0x10, relative > 0), (210, 0x8, relative < 0)]
    for target, flag, direction in candidates:
        requested = bool(s.movement & flag) or (s.vertical < 0 and direction and (s.d != 0 or s.action_lock >= 40))
        if not requested:
            continue
        if target not in s.target_move_locks:
            return NativeDecision("UNKNOWN", None, "缺少高跳目标 moveLock", "0x489E90")
        if ((s.action_lock <= s.target_move_locks[target] or s.frame_flags & 0x200000)
                and _contact_allowed(s)):
            return NativeDecision("ACCEPT", target, "原生高跳分支通过", "0x489E90")
    return NativeDecision("REJECT", None, "高跳输入、目标锁或接触条件不满足", "0x489E90")


def handle_border_escape(s: NativeInputState, airborne: bool):
    address = "0x487AB0" if airborne else "0x487990"
    if not s.movement & 0x20:
        return NativeDecision("REJECT", None, "原生没有识别到 DD", address)
    if s.border_escape_locked is None or s.max_spirit is None:
        return NativeDecision("UNKNOWN", None, "缺少原生结界锁或最大灵力", address)
    if s.border_escape_locked:
        return NativeDecision("REJECT", None, "原生结界锁已开启", address)
    if (airborne and s.action != 158) or (not airborne and not 150 <= s.action < 158):
        return NativeDecision("REJECT", None, "原生防御动作编号不在该分支范围", address)
    if s.max_spirit < 200 and s.effective_weather != 0:
        return NativeDecision("REJECT", None, "非快晴且最大灵力不足200", address)
    relative = s.horizontal * s.facing
    target = (226 if relative > 0 else 225) if airborne else (
        (222 if relative < 0 else 220) if s.vertical > 0 else (223 if relative > 0 else 224))
    return NativeDecision("ACCEPT", target, "原生结界方向分支通过", address)
