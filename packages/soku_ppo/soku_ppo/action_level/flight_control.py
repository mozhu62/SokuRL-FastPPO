"""飞翔转向、重新发动和松 D 是独立意图；不把结束动画视为全局决策锁。"""
from .mask_constraints import target_lock_reason
from .actions import AgentAction

CONTROL_SEMANTICS = "reimu_flight_native_counter_v6"
FLIGHT_ACTION = 214
FLIGHT_END_BLOCKS = (5, 6)


def flight_mode(state):
    if state.action != FLIGHT_ACTION:
        return "START"
    if state.action_block in FLIGHT_END_BLOCKS:
        return "RESTART"
    # 活跃段重新送 D 可能阻止松键退出；不能把上一快照的 D=0 当作已结束。
    # 原生若实际重新应用214，则由动作事件另记 RESTART，不靠按键猜代次。
    return "STEER"


def restart_input_reason(state):
    if not (state.cancellable or state.high_jump_cancellable) or state.hitstop:
        return "飞翔重新发动尚未开放原生输入窗口"
    # 各方向飞翔共用 214；缺少该锁回读只能记为未知，不能当作禁止重启。
    return target_lock_reason(AgentAction.FLY_8, state)


def flight_input_reason(state, kind):
    if state.action != FLIGHT_ACTION:
        return "当前不在飞翔"
    held = bool(state.keys[5])
    if kind == "stop_flight":
        return "" if held or state.control_button == 2 else "D 已松开，停止输入已提交"
    if kind == "flight":
        # 原生 48A560 可在 214 的结束段重新 setAction(214)，仍须检查锁和剩余移动次数。
        return restart_input_reason(state) if flight_mode(state) == "RESTART" else ""
    if state.action_block in FLIGHT_END_BLOCKS:
        return "结束段不能保持旧飞翔，可按原生条件选择重新发动"
    if not held and kind == "keep_flight":
        return "D 已松开；恢复飞翔须明确选择方向，不能继承旧保持意图"
    if kind == "keep_flight" and not state.control_action.startswith("FLY_"):
        return "尚无本控制器确认的飞翔方向"
    return ""


