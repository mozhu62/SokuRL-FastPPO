from __future__ import annotations

from soku_iql.bc_core.action_space import (
    ACTION_COUNT,
    ACTION_SCHEMA,
    NEUTRAL_ACTION_ID,
    action_catalog,
    decode,
    to_controller,
)


ACTION_IDS = list(range(ACTION_COUNT))


def controller_input(action_id: int) -> tuple[int, int, int, int, int, int]:
    """把 IQL 的屏幕绝对方向和 A/D/B/C 位转换成 DLL 的 h/v/A/B/C/D。"""
    direction, buttons = to_controller(action_id)
    horizontal = -1 if direction in (1, 4, 7) else 1 if direction in (3, 6, 9) else 0
    vertical = -1 if direction in (7, 8, 9) else 1 if direction in (1, 2, 3) else 0
    a, d, b, c = (int(value) for value in buttons)
    return horizontal, vertical, a, b, c, d


def is_graze_action(action_id: int) -> bool:
    direction, combat = decode(action_id)
    return bool(combat & 2 and direction != 5)

