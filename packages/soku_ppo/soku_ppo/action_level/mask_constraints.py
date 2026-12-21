"""Mask 只拒绝已知机制限制；证据缺失不等于游戏禁止。"""
from .catalog import SPECS, target_lock_actions
from .native_skill_selection import skill_selection


MASK_RULE_VERSION = "reimu_known_constraints_v2_native_forward_dash_lock"
FREE_GROUND = frozenset((*range(6), 10))
FREE_AIR = frozenset((6, 7, 8, 9, 208, 209, 210, 211, 212))


def target_lock_reason(action, state):
    spec = SPECS[action]
    # 489E90/48A380/48A470/48A560的锁比较均有HJ豁免；地面前冲不适用。
    if state.high_jump_cancellable and (spec.kind in ("high_jump", "air_dash", "flight")
            or spec.kind == "dash" and spec.game_actions == (201,)):
        return ""
    targets = target_lock_actions(action, state)
    locks = {game: move for game, move, _ in state.pattern_locks}
    # 多个目标是备选分支；只有所有分支都已读到且都被锁住，才能证明不可执行。
    if targets and all(target in locks and state.action_lock > locks[target] for target in targets):
        return "当前 actionLock 超过所有目标分支的 moveLock"
    return ""


def source_window_reason(action, state):
    """缺少图边时仍检查实时输入窗口，不把图覆盖范围当作游戏规则。"""
    spec = SPECS[action]
    if state.hitstop:
        return "当前处于 hitstop；等待输入窗口或原生先行输入"
    if (state.action in FREE_GROUND and not state.airborne
            and state.move_lock == state.action_lock == 0):
        return ""
    if (state.action in FREE_AIR and state.airborne and state.cancellable
            and state.move_lock <= 9 and state.action_lock <= 1):
        return ""
    if spec.kind in ("high_jump", "dash", "air_dash", "flight"):
        if state.high_jump_cancellable and state.action_lock >= 10:
            return ""
        if state.cancellable and state.move_lock <= 9 and state.action_lock < 10:
            return ""
        return "实时移动输入窗口尚未开放"
    if spec.kind in ("attack", "charge", "skill", "dash_attack", "followup"):
        if not state.cancellable:
            return "实时攻击取消窗口尚未开放"
        if spec.slot>=0 and spec.motion:
            selected=skill_selection(spec,state)
            if selected.status=="ACCEPT":
                return ""
            if selected.status=="REJECT":
                return selected.reason
            # 信息不全时保留目标锁检查，不把天气名称代替原生槽位使用状态。
        return target_lock_reason(action, state)
    if state.cancellable and state.move_lock <= 9 and state.action_lock == 0:
        return ""
    return "当前动作仍锁定普通移动输入"
