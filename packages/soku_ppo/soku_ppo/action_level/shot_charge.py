"""灵梦 1.10a 射击分支；动作编号相同不代表普通版与蓄力版相同。"""
from .actions import AgentAction as A


CONTROL_SEMANTICS = "reimu_flight_charge_control_v6_explicit_hold_neutral_wait"
B_SHOTS = frozenset((400, 401, 404, 406))
C_SHOTS = frozenset((410, 414, 416))
SHOT_ACTIONS = {
    400: (A.B5, A.CHARGE_5B), 401: (A.B6, A.CHARGE_6B),
    404: (A.JB, A.CHARGE_JB), 406: (A.J2B, A.CHARGE_J2B),
    410: (A.C5, A.CHARGE_5C), 414: (A.JC, A.CHARGE_JC),
    416: (A.J2C, A.CHARGE_J2C),
}
# 49AFE4..49AFF6：508 在前两段读取 C，松开后清除蓄力位；不泛化到未核对的技能。
CHARGE_SKILL_ACTIONS = {508: A.CHARGE_236C}
# 原生 update 的分支检查使用 pose，实时判断不能拿 Wiki 固定帧数覆盖游戏回读。
C_BRANCH_POSE = {410: 6, 414: 4, 416: 3}
C_NORMAL_EMIT_POSE = {410: 8, 414: 5, 416: 4}
C_CHARGED_EMIT_POSE = {410: 2, 414: 1, 416: 1}


def branch_variant(action, block, pose=None):
    if action in B_SHOTS:
        if block in (4, 5, 6, 7):
            return "charged"
        if block in (2, 3):
            return "normal"
    elif action in C_SHOTS:
        if block in (1, 2):
            return "charged"
        if block == 0 and pose is not None and pose > C_BRANCH_POSE[action]:
            return "normal"
    return "unknown"


def shot_emitted(action, block, pose):
    if action in B_SHOTS:
        return block in (2, 3, 6, 7)
    if action in C_SHOTS:
        return (block == 0 and pose >= C_NORMAL_EMIT_POSE[action]) or (
            block == 2 and pose >= C_CHARGED_EMIT_POSE[action])
    return False


def charge_input_active(action, block, pose=None):
    if action in B_SHOTS:
        return block in (0, 1, 4, 5)
    if action in C_SHOTS:
        return block == 1 or (block == 0 and (pose is None or pose <= C_BRANCH_POSE[action]))
    if action in CHARGE_SKILL_ACTIONS:
        return block in (0, 1)
    return False
