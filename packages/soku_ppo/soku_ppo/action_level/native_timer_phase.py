"""普通本地非卡牌流水线的秒表候选值；不改写源帧原生证据。"""


def projected_stopwatch(state, horizon):
    native = state.debug.native
    if not native.available or native.protocol_version < 3:
        return None, "MISSING_NATIVE_TIMER_SNAPSHOT"
    if not state.in_battle or state.scene != 5 or state.battle_mode not in (2, 3, 8):
        return None, "OUTSIDE_LOCAL_BATTLE_PIPELINE"
    if not 0 <= state.action < 600 or any(native.keys[6:]):
        return None, "CARD_SIDE_EFFECTS_NOT_PROJECTED"
    types = native.input_type, native.opponent_input_type
    if any(kind not in (0, 1, 2) for kind in types):
        return None, "UNKNOWN_NATIVE_INPUT_TYPES"
    if types == (0, 2):
        # 48838D/488407可在488BC2前返回，不能将普通路径的递减次数套给木偶恢复路径。
        return None, "PRACTICE_RECOVERY_CAN_SKIP_TIMER_TICK"
    # 46DEC0先调用一次physics再调用update/输入分发；488BC2正数减一，非正数不写。
    # 这是候选帧推演，实际触发仍须复核；停顿的动画推进数不能代替physics调用数。
    timer = native.stopwatch
    return (max(0, timer-horizon) if timer > 0 else timer), "STATIC_LOCAL_PHYSICS_COUNTDOWN"
