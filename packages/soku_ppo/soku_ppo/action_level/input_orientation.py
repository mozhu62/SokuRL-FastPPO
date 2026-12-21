"""按原生输入处理时的朝向编码命令，不把旧动画朝向当作固定输入基准。"""
import math
from .actions import AgentAction
from .catalog import SPECS
from .native_mechanics import basic_movement_turns

GROUND_TURN_PHASES = frozenset(("NATIVE_RECOVERY_BEFORE_INPUT", "LANDING_BEFORE_INPUT",
                               "AIR_SHOT_LANDING_RECOVERY", "RECOVERY_CONTROL_OPENS_BEFORE_INPUT"))


def toward_opponent(state):
    if not math.isfinite(state.x) or not math.isfinite(state.opponent_x):
        return state.facing
    # 469E80：相同横坐标保持原朝向，不用 >= 人为指定一侧。
    return 1 if state.opponent_x > state.x else -1 if state.opponent_x < state.x else state.facing


def command_orientation(action, source, context=None):
    if action in (AgentAction.AIR_TECH_FORWARD, AgentAction.AIR_TECH_BACK):
        # 4639B3..4639D8：先调用 469E80 转向对手，再用方向×水平输入选择 180/181。
        return toward_opponent(source), "NATIVE_AIR_TECH_TURN_BEFORE_INPUT"
    spec = SPECS[action]
    if spec.slot >= 0 and spec.motion:
        # 技能的 commandCombination 先按旧朝向解析，动作 update 才收招转身。
        # 移动方向比较使用转身后的朝向；两种输入阶段不能共用同一个预测朝向。
        return source.facing, "NATIVE_COMMAND_PARSER_FACING"
    directional = bool(spec.motion) or spec.direction not in (2, 5, 8)
    if (directional and context is not None and context.basis in (
            "RELEASED_FLIGHT_ENDING_BEFORE_INPUT", "RELEASED_VERTICAL_FLIGHT_TOUCHDOWN_BEFORE_INPUT")):
        # 4939AF..493A3A 在松 D 的结束段先向对手转身，再分发空冲/普通技输入。
        # 技能解析已在上方单独返回旧朝向；其他相对方向须使用该次原生转身后的基准。
        return context.state.facing, "NATIVE_FLIGHT_END_TURN_BEFORE_INPUT"
    if directional and basic_movement_turns(source):
        # 4637F4..463842 在判前走/后走之前调用 469E80，跨身时动画朝向可能仍旧。
        return toward_opponent(source), "NATIVE_GROUND_CONTROL_TURN_BEFORE_INPUT"
    if (directional and context is not None and context.basis in GROUND_TURN_PHASES
            and not context.state.airborne):
        # 收招/落地后的地面输入域先恢复朝向；命令仍记录原始 source，不改造回读。
        return toward_opponent(source), "NATIVE_GROUND_RECOVERY_TURN_BEFORE_INPUT"
    return source.facing, "OBSERVED_SOURCE_FACING"


def orientation_changed(state, facing, basis):
    if (basis in ("NATIVE_GROUND_RECOVERY_TURN_BEFORE_INPUT", "NATIVE_AIR_TECH_TURN_BEFORE_INPUT",
                  "NATIVE_GROUND_CONTROL_TURN_BEFORE_INPUT", "NATIVE_FLIGHT_END_TURN_BEFORE_INPUT")
            and toward_opponent(state) != facing):
        return "输入准备期间双方相对位置改变，原生转身后的方向基准已失效"
    return ""
