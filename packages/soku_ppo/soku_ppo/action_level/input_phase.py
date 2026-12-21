"""预测输入分发阶段的候选窗口；真正发送触发输入前必须用新快照复核。"""
from dataclasses import dataclass, replace
from .input_timing import activation_latency
from .catalog import SPECS
from .landing_phase import SHOT_LANDING_BLOCKS, shot_landing_state, landing_check_enabled, pose_at
from .flight_release import released_flight_input_state
from .native_input_projection import sequence_transition, projected_air_motion, effective_sequence, projected_collision
from .native_timer_phase import projected_stopwatch

RULE_VERSION = "reimu_update_before_input_v19_native_buffer_receipt_lifetime"
EXE_SHA256 = "f0db93660ceb8635a1921e0ba4686fcfbd5c492311dee6ef7061b7bada16731e"
# 分别核对过原生 advanceFrame 完成后的 setAction 分支；不是任意动画段尾都能恢复。
RECOVERY = {
    (50, 0): 0, (57, 0): 0, (151, 0): 0, (155, 0): 2,
    (159, 0): 0, (165, 0): 2, (197, 2): 0, (198, 2): 0, (199, 2): 0,
    (201, 3): 0, (204, 0): 0, (224, 3): 0, (225, 3): 9, (226, 3): 9,
    (302, 0): 0, (302, 1): 0, (304, 2): 0, (304, 6): 0,
    (306, 2): 9, (307, 0): 9, (322, 0): 0, (330, 0): 0,
    (402, 3): 2, (402, 7): 2, (418, 2): 0, (505, 4): 0, (530, 2): 0, (531, 2): 2,
    (143, 2): 0, (300, 0): 0, (301, 0): 0, (303, 0): 2, (305, 0): 0,
    (308, 2): 9, (309, 0): 9, (320, 0): 0, (321, 0): 0,
    (400, 3): 0, (400, 7): 0, (401, 3): 0, (401, 7): 0,
    (521, 4): 0, (540, 4): 0, (560, 3): 0, (561, 3): 0,
    (59, 3): 0, (65, 3): 0, (158, 0): 9, (408, 2): 0,
    (410, 0): 0, (410, 2): 0, (412, 2): 0,
    (414, 0): 9, (414, 2): 9, (414, 3): 0,
    (416, 0): 9, (416, 2): 9, (416, 3): 0,
    (550, 0): 0, (551, 0): 0,
    (53, 3): 0, (215, 0): 0, (541, 5): 0,
    (522, 4): 9, (522, 5): 0, (523, 4): 9, (523, 5): 0,
    (404, 3): 9, (404, 7): 9, (404, 8): 0,
    (406, 3): 9, (406, 7): 9, (406, 8): 0,
    (525, 3): 0, (526, 3): 0, (527, 4): 0, (528, 4): 0,
    (545, 4): 9, (546, 4): 9, (545, 6): 0, (546, 6): 0,
    (565, 6): 0, (565, 8): 0, (566, 6): 0, (566, 8): 0,
    (570, 5): 0, (571, 5): 0, (572, 5): 0, (573, 5): 0,
}
# common Player::update 的站立/蹲姿受击、防御分支分别调用 setAction(0/2)。
RECOVERY.update({(a, 0): 0 for a in (*range(50, 59), *range(150, 154), *range(159, 163))})
RECOVERY.update({(a, 0): 2 for a in (*range(60, 68), *range(154, 158), *range(163, 167))})
RECOVERY.pop((65, 0), None)
RECOVERY.pop((53, 0), None)
RECOVERY.update({(a, 4): 0 for a in (500, 501, 505, 506, 510, 511, 520, 521)})
RECOVERY.update({(a, 5): 0 for a in (502, 503, 507, 508, 512, 513)})
RECOVERY.update({(a, 4): 9 for a in (502, 503, 507, 508, 512, 513)})
RECOVERED_AIR = frozenset((*range(70, 90), 180, 181))
LANDING_RESET = frozenset((6, 7, 8, 9, 158, 202, 203, *range(208, 213), 214, *range(220, 227),
                          *RECOVERED_AIR, 306, 307, 308, 309))


@dataclass(frozen=True)
class InputPhase:
    state: object
    basis: str
    horizon: int

    def __post_init__(self):
        # 预测状态不能继承源帧的原生空间判定并冒充未来实时回读。
        timer, timer_basis = projected_stopwatch(self.state, self.horizon)
        object.__setattr__(self, "state", replace(self.state, projected_input=True,
                           projected_stopwatch=timer, timer_projection_basis=timer_basis))


@dataclass(frozen=True)
class ExecutionContext:
    state: object
    basis: str
    latency: int
    buffer_frames: int = 0
    press_latency: int = 0


def _sequence(state):
    for row in state.loaded_sequences:
        if row[0] == state.action_block:
            return effective_sequence(row)
    return None


def _flags(poses, frame, loop):
    if any(p[0] < 0 for p in poses):
        return None
    length = sum(max(1, p[0]) for p in poses)
    if not length or frame < 0 or (not loop and frame >= length):
        return None
    frame %= length
    for duration, flags in poses:
        duration = max(1, duration)
        if frame < duration:
            return flags
        frame -= duration
    return None


def sequence_cursor(state, row):
    poses = row[4]
    if state.offline_evidence:
        return state.action_frame
    if state.pose_frame is None or not 0 <= state.pose < len(poses):
        return None
    if not 0 <= state.pose_frame < poses[state.pose][0]:
        return None
    return sum(p[0] for p in poses[:state.pose])+state.pose_frame


def _free(state, action, horizon, basis):
    air = action == 9
    return InputPhase(replace(state, action=action, action_block=0, action_frame=0, pose=0, pose_frame=0, hitstop=0,
        flags=0x34 if air else 0x32 if action == 2 else 0x31,
        move_lock=0, action_lock=0, collision=0, charged=False,
        y=state.y if air else state.ground_height if state.ground_height is not None else state.y,
        speed_y=state.speed_y if air else 0., loaded_sequences=(),
        debug=replace(state.debug, airborne_mechanics=int(air))), basis, horizon)


def input_phase(state, horizon=1):
    if horizon < 1 or not state.flags_valid or not state.combat_valid:
        return None
    # 停顿帧仍能准备方向，但动画不会前进；触发时仍须用最新快照复核。
    advance = horizon-max(0, state.hitstop)
    if advance <= 0:
        return None
    # 0x487EA0 在角色 update 中先处理落地，0x46DFAE 随后才分发输入。
    # 地面高度来自游戏地形数组；离线只能使用可核对的地面记录，绝不统一假设 y=0。
    floor = state.ground_height
    row = _sequence(state)
    cursor = sequence_cursor(state, row) if row else None
    steps = advance-1
    projected_y = state.y + state.speed_y*steps
    if state.gravity_y is not None and state.gravity_y >= 0:
        projected_y -= state.gravity_y*steps*(steps+1)/2
    motion = projected_air_motion(state, row, cursor, advance)
    if motion is not None:
        projected_y = motion[0]
    if state.action in SHOT_LANDING_BLOCKS and floor is not None and state.speed_y <= 0 and projected_y <= floor:
        sequence = _sequence(state)
        if sequence:
            if cursor is None:
                return None
            pre_pose = pose_at(sequence[4], cursor+advance-1)
            if landing_check_enabled(state, pre_pose):
                view = shot_landing_state(state, floor)
                if view is not None:
                    return InputPhase(view, "AIR_SHOT_LANDING_RECOVERY", horizon)
            elif state.offline_evidence or state.debug.runtime_available and (
                    state.debug.airborne_mechanics == 0 or
                    state.character == 0 and motion is not None and state.y > floor):
                # 4AE6FC..4AE70D 按地形与 4C4 选择输入域，空中动画标记不等于实际离地。
                # 灵梦普通空中射击不设置 4C4；已确认下降到地面即可预测地面输入域，
                # 但保持真实 action/锁，不能把尚未收招的射击改成自由站立。
                flags = _flags(sequence[4], cursor+advance, sequence[3])
                if (flags is not None and _flags(sequence[4], cursor, sequence[3]) == state.flags
                        and sequence_transition(state, advance) is None):
                    view = replace(state, flags=flags & ~4, action_frame=state.action_frame+advance,
                        pose=pose_at(sequence[4], cursor+advance), hitstop=0,
                        debug=replace(state.debug, airborne_mechanics=0))
                    return InputPhase(view, "NATIVE_GROUND_INPUT_WITH_AIR_ANIMATION", horizon)
    # 飞翔触地后仍可能保持原生锁定，不能仅凭 y 到地面就预测为自由站立。
    if ((state.action in LANDING_RESET - {214} or state.action in (550, 551) and state.action_block >= 2)
            and (state.airborne or state.speed_y < 0) and floor is not None and state.speed_y <= 0
            and (state.action not in (6, 7, 8) or state.speed_y < 0)
            and (state.action not in RECOVERED_AIR or state.cancellable and state.move_lock == state.action_lock == 0)
            and projected_y <= floor):
        return _free(state, 10, horizon, "LANDING_BEFORE_INPUT")
    if row is None or cursor is None:
        return None
    block, move, lock, loop, poses = row
    # 实战以实际加载段和实时 flag 一致为前提；不拿历史导出的帧表覆盖 DLL 事实。
    current_flags = _flags(poses, cursor, loop)
    if current_flags is None or current_flags != state.flags or (move, lock) != (state.move_lock, state.action_lock):
        return None
    release = released_flight_input_state(state, advance)
    if release is not None:
        return InputPhase(release, "RELEASED_FLIGHT_ENDING_BEFORE_INPUT", horizon)
    length = sum(p[0] for p in poses)
    if state.action == 214 and block in (5, 6) and not loop and cursor+advance >= length:
        # 493560..493569 的 advanceFrame 结束会进入 497AEB 的空中中立；
        # 已触地时随后按地面输入域处理。只在真实结束段尾恢复，不能在飞翔刚触地时放行。
        grounded = floor is not None and state.speed_y <= 0 and projected_y <= floor
        return _free(state, 10 if grounded else 9, horizon, "FLIGHT_END_RECOVERY_BEFORE_INPUT")
    if (state.action, block) in RECOVERY and cursor+advance >= length:
        return _free(state, RECOVERY[state.action, block], horizon, "NATIVE_RECOVERY_BEFORE_INPUT")
    projected = replace(state, action_frame=state.action_frame+advance, hitstop=0,
        y=projected_y if motion is not None else state.y,
        speed_y=motion[1] if motion is not None else state.speed_y)
    if motion is not None and floor is not None and projected_y > floor:
        projected = replace(projected, debug=replace(projected.debug, airborne_mechanics=1))
    projected_cursor = cursor+advance
    transition = sequence_transition(state, advance)
    if transition is not None:
        target_block, elapsed = transition
        following = next((r for r in state.loaded_sequences if r[0] == target_block), None)
        if following is None:
            return None
        block, move, lock, loop, poses = effective_sequence(following)
        projected_cursor = elapsed
        projected = replace(projected, action_block=block, action_frame=elapsed)
    flags = _flags(poses, projected_cursor, loop)
    # 4957A9..4957CB：J2A 的循环段由动作计数 >10 主动推进，而非等循环动画结束。
    if state.action == 308 and block == 1 and state.action_frame+advance > 10:
        following = next((r for r in state.loaded_sequences if r[0] == 2), None)
        if following:
            block, move, lock, loop, poses = following
            projected_cursor = max(0, state.action_frame+advance-11)
            projected = replace(projected, action_block=2, action_frame=projected_cursor)
            flags = _flags(poses, projected_cursor, loop)
    # advanceFrame 会顺序推进非循环动画段；只有已核对的恢复分支才重置为中立。
    traversed = 0
    while flags is None and not loop and projected_cursor >= sum(p[0] for p in poses):
        length = sum(p[0] for p in poses)
        if length <= 0 or traversed >= 16:
            return None
        if (state.action, block) in RECOVERY:
            return _free(projected, RECOVERY[state.action, block], horizon, "NATIVE_RECOVERY_AFTER_SEQUENCE_TRANSITION")
        following = next((r for r in state.loaded_sequences if r[0] == block+1), None)
        if following is None:
            break
        block, move, lock, loop, poses = effective_sequence(following)
        projected_cursor -= length
        projected = replace(projected, action_block=block, action_frame=projected_cursor)
        flags = _flags(poses, projected_cursor, loop)
        traversed += 1
    if flags is None:
        return None
    pose_frame, pose = projected_cursor % sum(p[0] for p in poses), 0
    while pose < len(poses)-1 and pose_frame >= poses[pose][0]:
        pose_frame -= poses[pose][0]
        pose += 1
    projected = replace(projected, flags=flags, move_lock=move, action_lock=lock, pose=pose, pose_frame=pose_frame,
        collision=projected_collision(state, block))
    if (state.action in (6, 7, 8, 9, 202, 203, 208, 209, 210, 211, 212, 214, *SHOT_LANDING_BLOCKS)
            and floor is not None and projected_y <= floor
            and (state.offline_evidence or state.debug.runtime_available and (
                state.debug.airborne_mechanics == 0 or
                state.action == 214 and state.action_block in (5, 6) and state.cancellable and motion is not None))):
        # 输入域按当前位置判断；起跳首帧的向上速度不会让尚未离地的位置变成空中输入。
        return InputPhase(replace(projected, flags=flags & ~4, y=floor,
            debug=replace(state.debug, airborne_mechanics=0)), "NATIVE_GROUND_INPUT_WITH_AIR_ANIMATION", horizon)
    if state.action in (*RECOVERED_AIR, 197, 198, 199) and flags & 0x20 and move == lock == 0:
        return _free(projected, 9 if flags & 4 else 0, horizon, "RECOVERY_CONTROL_OPENS_BEFORE_INPUT")
    if flags != state.flags or projected.action_block != state.action_block:
        return InputPhase(projected, "NEXT_POSE_INPUT_FLAGS", horizon)
    if motion is not None and (motion[1] != state.speed_y or projected_y != state.y):
        return InputPhase(replace(projected, y=projected_y), "NATIVE_AIR_VELOCITY_BEFORE_INPUT", horizon)
    if state.hitstop > 0:
        # 松键/方向准备可跨过最后的 hitstop；触发前仍由 Resolver 检查真实新快照。
        # 动画标志没改变，也不能丢掉“准备结束时 hitstop 已结束”的输入阶段。
        return InputPhase(projected, "HITSTOP_ENDS_BEFORE_TRIGGER", horizon)
    if state.debug.native.protocol_version >= 3 and state.debug.native.stopwatch != 0:
        # 即使动画标志不变，秒表也可能先归零；将它作为独立候选条件而非假定通过。
        phase = InputPhase(projected, "NATIVE_STOPWATCH_BEFORE_INPUT", horizon)
        if phase.state.projected_stopwatch is not None:
            return phase
    return None


def preparation_phase(action, state):
    spec = SPECS[action]
    if (spec.kind == "guard" and state.action == 200 and state.action_block == 1
            and not state.hitstop and state.debug.runtime_available and state.debug.gp_short[0] >= 5):
        # 4926FE..49272A：送入后方向后，已越过最短前冲计数的角色先进入 204，再参与防御判定。
        view = replace(state, action=204, action_block=0, action_frame=0, pose=0,
            flags=0x431, move_lock=0, action_lock=10, loaded_sequences=(), collision=0)
        return InputPhase(view, "DASH_RELEASE_GUARD_BEFORE_COLLISION", 1)
    # 离线回放在回合边界没有上一帧按键（keys 为空元组），此时不能断言 D 处于按住状态。
    if (state.action == 214 and spec.kind in ("attack", "charge", "skill", "high_jump", "air_dash")
            and len(state.keys) >= 6 and state.keys[5]):
        # 攻击命令会松 D；不能拿旧的 D 保持状态预测“始终无法结束飞翔”。
        released = replace(state, keys=(*state.keys[:5], 0))
        if (spec.kind == "high_jump" and not state.hitstop and state.ground_height is not None
                and state.speed_x == 0 and state.speed_y < 0 and state.debug.gp_short[2] == 0
                and state.y > state.ground_height >= state.y+state.speed_y):
            ending = released_flight_input_state(released, 1)
            if ending is not None:
                # 493991 先松 D 进入 5/6 段，帧末垂直位移接地；下一次 493B03 走
                # block>=5 的 setAction(10)，随后分发上方向+D。不能改成 215 自由取消。
                # 仅推演无水平移动、已对准方向的这一个位移，避免外推转弯与未知地形。
                return _free(ending, 10, 2, "RELEASED_VERTICAL_FLIGHT_TOUCHDOWN_BEFORE_INPUT")
        return input_phase(released, max(activation_latency(action), activation_latency(action, state)))
    if (state.action in (200, 223) and state.action_block == 1
            and (state.action == 223 or state.cancellable) and not state.airborne
            and spec.kind in ("attack", "charge") and not spec.motion
            and spec.domain == "ground" and spec.game_actions not in ((320,), (321,), (322,))):
        # 4926FE / 4944A1：前冲与前结界松方向后分别等待计数 >5 / >12，随后转入 204。
        # 这里只准备松键，触发攻击仍必须等 Resolver 看到真实 204 或下一帧的合法窗口。
        view = replace(state, action=204, action_block=0, action_frame=0, pose=0,
                       flags=0x431, move_lock=0, action_lock=10, loaded_sequences=(), collision=0)
        return InputPhase(view, "RELEASE_FORWARD_DASH_BEFORE_ATTACK",
                          max(13 if state.action == 223 else 6, activation_latency(action, state)))
    # 允许在原有短准备窗口内先等一帧；省去 release 不等于必须提前触发攻击。
    return input_phase(state, max(activation_latency(action), activation_latency(action, state)))
