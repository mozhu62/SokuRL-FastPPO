"""组合已还原的非卡牌输入分支；这是审计模型，不调用游戏，也不替换线上Mask。"""
from .air_movement import handle_air_dash, handle_normal_flight
from .ground_dash import handle_ground_dash
from .normal_attacks import handle_normal_attacks
from .skills import handle_skills
from .state import NativeDecision, NativeInputState
from .system_inputs import handle_border_escape, handle_high_jump_input

SCOPE = "灵梦0x4AE670非卡牌handleInputs；必须提供该函数入口的同步快照，不含更早的普通方向/受身和update"


def _result(status, action, reason, address="0x4AE670"):
    return NativeDecision(status, action, reason, address, SCOPE)


def resolve_reimu_input(s: NativeInputState):
    if s.facing not in (-1, 1) or len(s.buffered_keys) != 8:
        return _result("UNKNOWN", None, "朝向或普通键缓存不完整")
    if s.e or s.f or s.buffered_keys[6] or s.buffered_keys[7]:
        return _result("OUT_OF_SCOPE", None, "存在E/F输入；按用户要求不处理卡牌分支")
    cancellable, hj = bool(s.frame_flags & 0x20), bool(s.frame_flags & 0x200000)
    if cancellable or hj:
        if 700 <= s.command < 800:
            return _result("OUT_OF_SCOPE", None, "原生700..799直接命令分支超出本次非卡牌控制范围")
        if s.grounded is None:
            return _result("UNKNOWN", None, "缺少原生isGrounded，不推演空地域")
        if s.grounded:
            if hj and s.action_lock > 9 and s.vertical < 0:
                relative = s.horizontal * s.facing
                target = 209 if relative > 0 else (210 if relative < 0 else 208)
                return _result("ACCEPT", target, "原生高跳标志+锁>9，优先进入handleHJ", "0x4AE71D")
            movements = (lambda: handle_border_escape(s, airborne=False),
                         lambda: handle_high_jump_input(s), lambda: handle_ground_dash(s))
        else:
            # 原生允许2次空中移动；WEATHER_TEMPEST(10)使次数加1，不加入自定高度余量。
            if s.effective_weather < 0:
                return _result("UNKNOWN", None, "缺少原生有效天气")
            limit = 2 + int(s.effective_weather == 10)
            movements = (lambda: handle_border_escape(s, airborne=True),
                         lambda: handle_air_dash(s, True, limit, 2),
                         lambda: handle_air_dash(s, False, limit, 2),
                         lambda: handle_normal_flight(s, limit))
        for attempt in movements:
            decision = attempt()
            if decision.status != "REJECT":
                return decision
    if s.stopwatch_84c is None:
        return _result("UNKNOWN", None, "缺少原生stopwatchTimeLeft")
    if s.stopwatch_84c or not cancellable:
        return _result("REJECT", None, "stopwatch或cancellable外层门禁阻止攻击", "0x4AE7C5")
    if s.command & 0x6666:
        decision = handle_skills(s)
        if decision.status != "REJECT":
            return decision
    return handle_normal_attacks(s)
