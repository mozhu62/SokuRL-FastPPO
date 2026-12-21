"""按游戏真实历史确认旧方向退出解析窗口，不用发送时间估算接收时间。"""
from dataclasses import dataclass


@dataclass(frozen=True)
class DirectionHistory:
    cleared: bool
    basis: str
    window: int
    observed: int


def direction_history(state, window):
    debug = state.debug
    if not debug.available:
        return DirectionHistory(False, "INPUT_HISTORY_UNAVAILABLE", window, 0)
    required = min(window, debug.command_buffer_size)
    history = debug.command_buffer[-required:] if required else ()
    if len(history) != required:
        return DirectionHistory(False, "INPUT_HISTORY_INCOMPLETE", window, len(history))
    # 0x487020中的NRNR/NLNL匹配15项，N07/N08/N09匹配20项。
    # 原始方向编码位于低4位；整个窗口都无方向是旧方向已退出的充分证据。
    # 这不是“有旧方向就绝对不能出招”的结论，只是控制器的输入隔离策略。
    neutral = not any(value & 15 for value in history)
    if (neutral and not any(state.keys[:2]) and not debug.movement_combination
            and not debug.command_combination):
        return DirectionHistory(True, "NATIVE_HISTORY_DIRECTION_WINDOW_CLEAR", window, len(history))
    return DirectionHistory(False, "NATIVE_HISTORY_STILL_CONTAINS_DIRECTION", window, len(history))
