"""已核对原生 update 的计数分支与速度变化；只用于输入准备阶段。"""
from .landing_phase import landing_check_enabled, pose_at
from functools import lru_cache


# (动作, 段) -> (下一段, 从当前动作计数起算的首次可达帧)。
# 402/531 在 advanceFrame 前判断，412 在其后判断，不能统一按动画 loop 处理。
TIMED_SEQUENCE_ENDS = {(402, 2): (3, 12), (412, 1): (2, 21), (531, 1): (2, 19),
    (404, 2): (3, 21), (406, 2): (3, 21), (404, 6): (7, 21), (406, 6): (7, 21),
    (525, 1): (2, 12), (526, 1): (2, 12), (527, 1): (2, 12),
    (525, 2): (3, 52), (526, 2): (3, 52), (527, 2): (3, 52),
    (410, 1): (2, 25), (414, 1): (2, 25), (416, 1): (2, 25)}
SKILL_LOOP_OFFSETS = {502: 1, 503: 1, 507: 2, 508: 2, 512: 1, 513: 1}


@lru_cache(maxsize=2048)
def effective_sequence(row):
    # advanceFrame 每次先加 1，再比较 duration；原表 duration=0 的姿势仍占一个逻辑帧。
    # 档案保留原值，仅推演时换算，不能把已经实际观察到的一帧删除。
    if any(p[0] == 0 for p in row[4]) and not any(p[0] < 0 for p in row[4]):
        return (*row[:4], tuple((max(1, d), f) for d, f in row[4]))
    return row


def sequence_transition(state, advance):
    rule = TIMED_SEQUENCE_ENDS.get((state.action, state.action_block))
    if rule:
        block, opening = rule
    elif state.action in SKILL_LOOP_OFFSETS and state.action_block == 3 and state.debug.runtime_available:
        block = 4
        opening = (state.debug.gp_short[3]+SKILL_LOOP_OFFSETS[state.action])*10+1
    else:
        return None
    remaining = opening-state.action_frame
    return (block, advance-remaining) if 0 < remaining <= advance else None


def projected_air_motion(state, row, cursor, advance):
    jump = (state.action in (6, 7, 8, 208, 209, 210, 211, 212) and state.action_block > 0
            or state.action == 304 and state.action_block == 1)
    ending_flight = state.action == 214 and state.action_block in (5, 6)
    ordinary_b = state.action in (404, 406) and state.action_block < 8
    skill = state.action in (*SKILL_LOOP_OFFSETS, 522, 523) and state.action_block <= 4
    air_dash = state.action in (202, 203) and state.action_block > 0
    uniform = jump or ending_flight or ordinary_b or air_dash
    if (state.action not in (9, 414, 416) and not uniform and not skill) or row is None or cursor is None:
        return None
    y, speed = state.y, state.speed_y
    gravity = state.gravity_y
    for step in range(advance):
        pose = pose_at(row[4], cursor+step)
        if skill:
            transition = sequence_transition(state, step)
            block = transition[0] if transition is not None else state.action_block
            # 498DD1/49A7F1：技能的第 4 段在 advanceFrame 前扣重力，第 3 段不扣。
            if block == 4:
                speed -= 0.6000000238418579
        elif state.action == 9 or uniform:
            if gravity is None:
                return None
            speed -= 0.6000000238418579 if state.action == 9 and gravity == 0 else gravity
            if state.action in (208, 209, 210, 211, 212):
                speed = max(speed, -20.)
        elif landing_check_enabled(state, pose):
            # 497A66/497EAF 写入并扣除 EXE 常量 0x85BC6C；此前射击姿势不扣重力。
            speed -= 0.6000000238418579
        # 487EA0 与技能输入先判断当前位置，最后才积分这一帧的位移。
        if step+1 < advance:
            y += speed
        if ordinary_b and sequence_transition(state, step+1) is not None:
            # 4969E5/496FE4：advanceFrame 推进第 2/6 段后写入 0x85BC68，下一帧起生效。
            gravity = 0.3499999940395355
    return y, speed


def projected_collision(state, block):
    # 495DF7/496690/496F14 等射击发射分支直接写 collisionType=1。
    # 它是原生取消判据，不能解释成“必然命中了对手”；仅在确定进入普通发射段时推演。
    if (state.action in (400, 401, 402, 404, 406) and state.action_block < 2
            and block == 2 and (state.action == 402 or not state.charged) and state.debug.runtime_available):
        return 1
    if (state.action in (400, 401, 404, 406) and state.charged and state.action_block == 5
            and block == 6 and state.debug.runtime_available):
        # 495D50/4962AB/496A68：蓄力分支进入第 6 段时启动发射计数，同次 update 写碰撞 1。
        return 1
    return state.collision
