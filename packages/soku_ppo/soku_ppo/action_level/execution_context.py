"""用当前回读约束输入准备阶段；不把已发生的错误动作改判为成功。"""
from dataclasses import replace
from .catalog import SPECS, expected_actions


ATTACK_KINDS = frozenset(("attack", "charge", "skill", "dash_attack", "followup"))


def runtime_airborne(state):
    if state.debug.runtime_available and state.debug.airborne_mechanics in (0, 1):
        return bool(state.debug.airborne_mechanics)
    return state.airborne


def landing_input_reason(action, state):
    if SPECS[action].kind not in ATTACK_KINDS | {"air_dash"}:
        return ""
    if runtime_airborne(state) != state.airborne:
        return "空地实时机制与动画标记正在切换，等待一致回读"
    # 原生落地检查使用当前位置，额外扣除“未来若干帧下降余量”会错禁低空出招。
    # 允许准备输入；真正落地时由每帧空地域和 execution_context_reason 撤销失效请求。
    return ""


def preparation_context_reason(action, source, current):
    spec = SPECS[action]
    if spec.kind not in ATTACK_KINDS | {"air_dash"}:
        return ""
    if spec.kind == "dash_attack" and current.action != 200:
        return "冲刺攻击触发前已离开前冲，撤销尚未送出的攻击键"
    dynamic_skill = spec.slot >= 0 and spec.motion and spec.domain == "both"
    if not dynamic_skill and runtime_airborne(source) != runtime_airborne(current):
        return "输入准备期间空地状态改变，撤销尚未完成的输入请求"
    if (spec.motion or spec.direction not in (2, 5, 8)) and source.facing != current.facing:
        return "输入准备期间人物转身，原方向指令已失效"
    if not dynamic_skill and expected_actions(action, source) != expected_actions(action, current):
        return "输入准备期间技能装备或预期动作分支改变"
    if current.action in (200, 201, 202, 203) and current.action != source.action:
        return "输入准备期间先触发了冲刺，撤销原攻击请求"
    return ""


def unexpected_action_reason(executor, state):
    source = executor.source
    ground_pairs = {306: (300, 301), 307: (302,), 308: (303,),
                    404: (400,), 406: (402,), 414: (410,), 416: (412,)}
    ground_targets = {target for expected in executor.record.expected_game_actions
                      for target in ground_pairs.get(expected, ())}
    if executor.spec.slot >= 0:
        ground = replace(source, flags=source.flags & ~(1 << 2),
                         debug=replace(source.debug, airborne_mechanics=0))
        ground_targets.update(expected_actions(executor.action, ground))
    if runtime_airborne(source) and not runtime_airborne(state) and state.action in ground_targets:
        return "预期空中动作，攻击键生效时已落地，实际触发了地面动作"
    if source.facing != state.facing and (executor.spec.motion or executor.spec.direction not in (2, 5, 8)):
        return "输入期间人物转身，相对方向改变，实际触发了其他攻击"
    if any(row["action"] in (200, 201, 202, 203) and row["action"] != source.action
           for row in executor.record.game_samples):
        return "输入期间出现冲刺转换，实际触发了其他攻击"
    if executor.spec.parser_bit and executor.record.command_recognized is False:
        return "技能指令未被解析器识别，按键实际触发了其他攻击"
    return "进入非预期攻击动作：实际动作与请求目标不一致"
