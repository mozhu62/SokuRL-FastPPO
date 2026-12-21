"""隔离持续方向意图与原生 15 帧 NRNR/NLNL 双击识别。"""
from .catalog import SPECS
from .flight_control import flight_mode
from .native_command_parser import DOUBLE_TAPS, parse_history


def horizontal_double_tap_risk(direction, state=None):
    if state is None or not state.debug.available:
        return True
    horizontal = 2 if (direction == 6) == (state.facing > 0) else 1
    history = (*state.debug.command_buffer, horizontal)[-15:]
    parsed = parse_history(history, state.facing, mappings=state.debug.native.parser_codes, patterns=DOUBLE_TAPS)
    return not parsed.known or bool(parsed.movement & (1 if horizontal == 2 else 2))


def flight_prefix_frames(action, state=None):
    spec = SPECS[action]
    if spec.kind != "flight" or spec.direction not in (4, 6):
        return 0
    # 回放回合边界处没有可用的上一帧按键（keys 为空元组），不能直接索引。
    # 按"尚未按住 D"处理，与未知输入状态一致，仍要求完整的前缀松键帧。
    keys = state.keys if state is not None else ()
    if len(keys) < 6:
        return 2
    if flight_mode(state) == "STEER" and keys[5]:
        return 0
    if not horizontal_double_tap_risk(spec.direction, state):
        return 0
    # D 已松开时直接在中立按 D 即可产生隔离沿，不再多松一帧使活跃飞翔提前结束。
    return 1 if not keys[5] else 2


def walk_prefix_frames(action, state=None):
    spec = SPECS[action]
    if spec.kind != "hold" or spec.direction not in (4, 6):
        return 0
    return 2 if horizontal_double_tap_risk(spec.direction, state) else 0
