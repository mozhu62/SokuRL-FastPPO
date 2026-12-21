"""还原灵梦 handleInputs 的普通 A/B/C 分支；不将蓄力释放冒充第二次发动。"""
from .state import NativeDecision, NativeInputState
from .ground_dash import _contact_allowed

SCOPE = "已进入0x4B02A5之后的普通技阶段；更早的移动、技能和道具门禁由调用方独立处理"


def _result(status, target, reason):
    return NativeDecision(status, target, reason, "0x4B02A5..0x4B0D71", SCOPE)


def _try(s, target, contact=True, repeat_self=False):
    if contact and not _contact_allowed(s):
        return None
    if target not in s.target_move_locks:
        return _result("UNKNOWN", None, f"缺少 getMoveLock({target})")
    if s.action_lock <= s.target_move_locks[target] or (repeat_self and s.action == target):
        return _result("ACCEPT", target, "普通技原生方向、锁和接触条件通过")
    return None


def _a(s):
    bx, by = s.buffered_keys[:2]
    forward = s.horizontal * s.facing > 0 or bx * s.facing > 0
    back = s.horizontal * s.facing < 0 or bx * s.facing < 0
    down = s.vertical > 0 or by > 0
    if s.grounded:
        if s.action == 200 and s.vertical == 0 and forward:
            result = _try(s, 305, contact=False)
            if result:
                return result
        if down and forward:
            result = _try(s, 304)
            if result:
                return result
        if down:
            result = _try(s, 303)
            if result:
                return result
        if s.vertical == 0 and forward:
            result = _try(s, 302)
            if result:
                return result
        if s.vertical >= 0 and back:
            result = _try(s, 330, repeat_self=True)
            if result:
                return result
        if _contact_allowed(s) and s.action in (300, 320, 321):
            return _result("ACCEPT", {300: 320, 320: 321, 321: 322}[s.action], "原生A链独立分支")
        if s.distance_x is None or s.close_a_distance is None:
            return _result("UNKNOWN", None, "缺少原生近远A距离条件")
        if abs(s.distance_x) > s.close_a_distance:
            result = _try(s, 301)
            if result:
                return result
        return _try(s, 300)
    if (s.vertical < 0 or by < 0) and s.horizontal == 0:
        result = _try(s, 309)
        if result:
            return result
    if down:
        result = _try(s, 308)
        if result:
            return result
    if s.vertical == 0 and forward:
        result = _try(s, 307)
        if result:
            return result
    return _try(s, 306)


def _shot(s, heavy):
    bx, by = s.buffered_keys[:2]
    forward = s.horizontal * s.facing > 0 or bx * s.facing > 0
    down = s.vertical > 0 or by > 0
    if s.grounded:
        if s.action == 200 and s.vertical == 0 and forward:
            result = _try(s, 418 if heavy else 408, contact=False)
            if result:
                return result
        if s.current_spirit is None:
            return _result("UNKNOWN", None, "缺少原生当前灵力")
        if s.current_spirit < 200:
            return None
        if down:
            result = _try(s, 412 if heavy else 402)
            if result:
                return result
        if not heavy and s.vertical == 0 and forward:
            result = _try(s, 401)
            if result:
                return result
        return _try(s, 410 if heavy else 400)
    if s.current_spirit is None:
        return _result("UNKNOWN", None, "缺少原生当前灵力")
    if s.current_spirit < 200:
        return None
    if down:
        result = _try(s, 416 if heavy else 406)
        if result:
            return result
    return _try(s, 414 if heavy else 404)


def handle_normal_attacks(s: NativeInputState):
    if not s.frame_flags & 0x20:
        return _result("REJECT", None, "原生普通攻击分支要求 cancellable")
    if s.key_up_counts is None or len(s.key_up_counts) < 3 or s.grounded is None:
        return _result("UNKNOWN", None, "缺少原生 keyUp 计数或 isGrounded 结果，不能用按键布尔值替代")
    # 按A、B、C优先级尝试；高优先级按键没有合法目标时，原生还可能进入后续按键分支。
    for index, raw in enumerate((s.a, s.b, s.c)):
        if not (0 < s.key_up_counts[index] < 3 or raw == 2 or s.buffered_keys[index+2] != 0):
            continue
        result = _a(s) if index == 0 else _shot(s, heavy=index == 2)
        if result:
            return result
    return _result("REJECT", None, "未触发A/B/C输入，或所有候选均不满足原生条件")
