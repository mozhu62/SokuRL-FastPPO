"""灵梦普通技的逐招取消关系；动作编号来自 SokuLib Action.hpp。"""

A = 1
B = 4
C = 8

# 方向使用相对朝向的小键盘记法。这里只记录普通技能够直接接出的普通技／射击。
NORMAL_CANCELS = {
    300: ({5, 6, 3}, B | C),   # 近 A：AA、6A／3A、射击
    320: ({5, 6, 3}, B | C),   # AA：AAA、6A／3A、射击
    321: ({5}, B | C),         # AAA：AAAA 或射击
    330: ({6, 3}, B | C),      # 4A：不能派生 AA
    301: ({6, 3}, B | C),      # 远 A
    303: ({6, 3}, B | C),      # 2A
    302: (set(), B | C),      # 6A
    306: ({6, 3, 8}, B | C),  # JA：J6A／J2A／J8A 或射击
    307: (set(), B | C),      # J6A
    308: (set(), B | C),      # J2A
    309: (set(), B | C),      # J8A
    400: (set(), C), 401: (set(), C), 402: (set(), C),
    404: (set(), C), 405: (set(), C), 406: (set(), C),
}

# 这些招式只能用必杀技或符卡取消。Joint144 的单帧 B/C 无法证明是必杀技指令。
SPECIAL_OR_SPELL_ONLY = {304, 305}
SPELL_ONLY = {322, 408, 418}


def normal_cancel_allowed(action: int, attack: int, direction: int,
                          facing: int, charged: bool) -> bool:
    """仅判定普通技目标；必杀技指令需要另行识别完整的方向输入历史。"""
    if charged and action in (302, 304):
        return False
    if action in SPECIAL_OR_SPELL_ONLY or action in SPELL_ONLY:
        return False
    if action not in NORMAL_CANCELS:
        return False
    # 面向左时把左右方向完整镜像，不能让绝对 3 被误判为相对 3。
    relative = ({1: 3, 3: 1, 4: 6, 6: 4, 7: 9, 9: 7}.get(direction, direction)
                if facing < 0 else direction)
    a_directions, shots = NORMAL_CANCELS[action]
    if attack == A:
        return relative in a_directions
    return bool(attack & shots)
