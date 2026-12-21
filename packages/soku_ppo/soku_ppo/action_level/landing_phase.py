"""空中射击的落地是同一 GameAction 的恢复段，不能视作零锁定中立。"""
from dataclasses import replace

# 对应 4967E0/496DDB/497A86/497ECF 的 setSequence 落地分支。
SHOT_LANDING_BLOCKS = {404: 8, 406: 8, 414: 3, 416: 3}


def pose_at(poses, frame):
    if not poses:
        return 0
    frame %= sum(max(1, p[0]) for p in poses)
    for index, (duration, _) in enumerate(poses):
        duration = max(1, duration)
        if frame < duration:
            return index
        frame -= duration
    return len(poses)-1


def landing_check_enabled(state, pose):
    if state.action == 414:
        return state.action_block == 0 and pose >= 8 or state.action_block == 2 and pose >= 4
    if state.action == 416:
        return state.action_block == 0 and pose >= 4 or state.action_block == 2 and pose >= 1
    return True


def shot_landing_state(state, floor):
    target = SHOT_LANDING_BLOCKS.get(state.action)
    if target is None or not state.airborne or state.action_block >= target:
        return None
    row = next((r for r in state.loaded_sequences if r[0] == target), None)
    if row is None or not row[4]:
        return None
    _, move, lock, _, poses = row
    return replace(state, action_block=target, action_frame=0, pose=0, pose_frame=0, hitstop=0,
        flags=poses[0][1], move_lock=move, action_lock=lock, y=floor, speed_y=0,
        collision=0, contact=False, debug=replace(state.debug, airborne_mechanics=0))
