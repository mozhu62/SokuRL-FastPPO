"""对应原生空冲、飞行入口；只描述发动分支，不预测之后的飞行持续时间。"""
from .state import NativeDecision, NativeInputState
from .ground_dash import _contact_allowed


def _decision(status, action, reason, address):
    return NativeDecision(status, action, reason, address,
        "原生空中移动辅助函数；调用方空地域、外层门禁及更高优先级输入须另行核验")


def _common(s, target, air_move_limit, address):
    if s.air_dash_count is None or s.y is None or s.speed_y is None:
        return _decision("UNKNOWN", None, "缺少原生空中次数或位置/速度", address)
    if s.air_dash_count >= air_move_limit:
        return _decision("REJECT", None, "原生空中移动次数已用完", address)
    if s.speed_y > 0 and s.y <= 100:
        return _decision("REJECT", None, "上升且高度不超过100；原生实际高度门槛", address)
    if target not in s.target_move_locks:
        return _decision("UNKNOWN", None, "缺少对应目标 moveLock", address)
    if s.action_lock > s.target_move_locks[target] and not s.frame_flags & 0x200000:
        return _decision("REJECT", None, "目标锁不满足且无高跳取消豁免", address)
    if not _contact_allowed(s):
        return _decision("REJECT", None, "当前攻击未形成原生允许的接触", address)
    return None


def handle_air_dash(s: NativeInputState, forward: bool, air_move_limit=2, cancel_sequence=2):
    target, address = (202, "0x48A380") if forward else (203, "0x48A470")
    right = (s.facing == 1) == forward
    if not s.movement & (1 if right else 2):
        return _decision("REJECT", None, "没有对应屏幕方向的双击解析位", address)
    if s.action == target and s.action_block < cancel_sequence:
        return _decision("REJECT", None, "同向空冲还没进入允许再次空冲的段", address)
    blocked = _common(s, target, air_move_limit, address)
    return blocked or _decision("ACCEPT", target, "原生空冲条件通过", address)


def handle_normal_flight(s: NativeInputState, air_move_limit=2):
    if not s.d or not (s.horizontal or s.vertical):
        return _decision("REJECT", None, "飞行要求 D 与非中立方向", "0x48A560")
    blocked = _common(s, 214, air_move_limit, "0x48A560")
    return blocked or _decision("ACCEPT", 214, "原生飞行发动条件通过；后续收放由update独立处理", "0x48A560")
