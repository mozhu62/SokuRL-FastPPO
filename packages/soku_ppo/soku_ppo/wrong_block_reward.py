from __future__ import annotations


WRONG_BLOCK_ACTION_MIN = 159
WRONG_BLOCK_ACTION_MAX = 166


def wrong_block_started(previous, current) -> bool:
    """进入错防、动作计时回退或新的命中停顿时计一次；冻结帧不重复扣分。"""
    action = int(current.action)
    if not WRONG_BLOCK_ACTION_MIN <= action <= WRONG_BLOCK_ACTION_MAX:
        return False
    previous_action = int(previous.action)
    return (not WRONG_BLOCK_ACTION_MIN <= previous_action <= WRONG_BLOCK_ACTION_MAX or
            action != previous_action or
            int(current.actionFrameCount) < int(previous.actionFrameCount) or
            int(current.hitstop) > int(previous.hitstop))
