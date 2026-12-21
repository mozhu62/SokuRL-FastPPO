"""与原生分发器一致的即时状态门禁，不推演未来招式或加入战术规则。"""


def grounded(state):
    if state.projected_input:
        return not state.airborne
    native = state.debug.native
    if native.available:
        return bool(native.grounded)
    return not bool(state.debug.airborne_mechanics) if state.debug.runtime_available else not state.airborne


def air_tech_source(state):
    # 463CE0 的来源范围；能否受身仍要继续检查 untech、Limit、血量和 flags。
    return 50 <= state.action < 150 and state.y > 0 and not grounded(state)


def basic_movement_turns(state):
    # 4636D0 不检查 actionLock；6/7/8 的起跳阶段明确跳过普通方向分支。
    return (0 <= state.action < 50 and state.action not in (6, 7, 8)
            and grounded(state) and state.move_lock == 0 and state.hitstop == 0
            and (not state.debug.native.available or state.debug.native.opponent_time_stop == 0))


def forward_dash_continuation(action, state):
    from .catalog import SPECS
    spec = SPECS[action]
    if spec.kind != "dash" or spec.game_actions != (200,) or state is None:
        return False
    if state.action != 200 or state.action_block not in (0, 1) or not grounded(state):
        return False
    # 4926FE..49272A：保持前方向可继续200，但原生计数超过45仍强制进入204。
    return not (state.action_block == 1 and state.debug.runtime_available and state.debug.gp_short[0] >= 45)


def ground_dash_reason(action, state):
    from .catalog import SPECS
    spec = SPECS[action]
    if spec.kind != "dash":
        return ""
    if forward_dash_continuation(action, state):
        return ""
    target = spec.game_actions[0]
    # 48A220：前冲没有后撤分支的高跳取消锁豁免；图中的通用 dash 边不能覆盖它。
    if target == 200 and state.action == 204:
        return "原生前冲收招204不能直接重入前冲"
    if state.action >= 300 and state.collision in (0, 3):
        return "原生前后冲要求当前攻击段存在非零且非无敌碰撞"
    locks = {game: move for game, move, _ in state.pattern_locks}
    if target in locks and state.action_lock > locks[target]:
        if target != 201 or not state.high_jump_cancellable:
            return "原生前冲目标锁不满足，高跳取消不能豁免" if target == 200 else "原生后撤目标锁不满足且无高跳取消豁免"
    return ""


def skill_input_reason(action, state):
    from .catalog import SPECS
    spec = SPECS[action]
    if spec.slot < 0 or not spec.motion:
        return ""
    from .native_skill_selection import skill_selection
    selected=skill_selection(spec,state)
    if selected.status=="REJECT":
        return selected.reason
    if selected.status=="ACCEPT":
        return ""
    # 4AED0E..4B02A4 与 canSpendSpirit：普通缓存不能跳过技能源的碰撞门禁。
    if state.action >= 300 and state.collision in (0, 3):
        return "原生技能输入要求当前攻击段存在非零且非无敌碰撞"
    native = state.debug.native
    if native.available and native.confusion != 0:
        return "原生0x524状态尚未解除，技能输入被游戏禁止"
    if spec.slot == 2 and state.skills[2] == 1 and native.available and native.reimu_8ba > 0:
        return "灵梦421替换技的原生8BA占用状态尚未解除"
    return ""


def aerial_movement_contact_reason(action, state):
    from .catalog import SPECS
    from .flight_control import flight_mode
    spec = SPECS[action]
    if spec.kind not in ("high_jump", "air_dash", "flight"):
        return ""
    if spec.kind == "flight" and flight_mode(state) == "STEER":
        return ""
    # 4AE713..4AE71D的地面HJ直接分支先于普通高跳辅助函数，绕过其接触比较。
    if (spec.kind == "high_jump" and grounded(state)
            and state.high_jump_cancellable and state.action_lock >= 10):
        return ""
    # 489E90、48A380、48A470、48A560的普通辅助分支均保留攻击接触门禁。
    if state.action >= 300 and state.collision in (0, 3):
        return "原生高跳/空冲/飞翔发动要求当前攻击段存在非零且非无敌碰撞"
    return ""


def attack_entry_reason(action, state):
    from .catalog import SPECS
    spec = SPECS[action]
    if spec.kind not in ("attack", "charge", "skill", "dash_attack"):
        return ""
    # 4AE7C5的攻击外层入口在移动分支之后；秒表不构成全局移动/松键锁。
    if not state.cancellable:
        return "原生攻击入口没有cancellable标志"
    native = state.debug.native
    if state.projected_input and state.projected_stopwatch is not None and state.projected_stopwatch != 0:
        return "原生秒表候选计数尚未归零，预测攻击入口未开放"
    if (not state.projected_input and native.available and native.protocol_version >= 3
            and native.stopwatch != 0):
        return "原生秒表计数非零，攻击入口未开放"
    # 旧协议和预测帧没有当前调用点的秒表值，不能据此宣布该条件已通过。
    return ""
