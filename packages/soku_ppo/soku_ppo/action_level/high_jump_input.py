"""高跳准备时长必须与实际按键序列和原生前冲段边界一致。"""
from .catalog import SPECS


def high_jump_prefix_frames(action, state=None):
    spec = SPECS[action]
    if (spec.kind != "high_jump" or state is None or state.action != 200
            or state.action_block != 0 or spec.direction not in (8, 9)):
        return 1
    row = next((r for r in state.loaded_sequences if r[0] == 0), None)
    following = next((r for r in state.loaded_sequences if r[0] == 1), None)
    if row is None or following is None or row[3]:
        return 1
    poses = row[4]
    if (not 0 <= state.pose < len(poses)
            or poses[state.pose][1] != state.flags
            or (row[1], row[2]) != (state.move_lock, state.action_lock)):
        return 1
    if state.offline_evidence:
        cursor = state.action_frame
    elif state.pose_frame is not None and 0 <= state.pose_frame < poses[state.pose][0]:
        cursor = sum(p[0] for p in poses[:state.pose])+state.pose_frame
    else:
        return 1
    remaining = sum(p[0] for p in poses)-cursor
    # 旧 BC 的 2→8/9 输入需要三帧；改为方向+D 后保留这段真实准备窗口，
    # 在前冲首段末尾多保持一帧前方向，D 仍等 Resolver 核验第 1 段后才触发。
    if 1 < remaining <= len(spec.motion)+1:
        return max(1, remaining-1)
    return 1
