"""指令准备和原生输入分发的时间合同；不以动作回读帧冒充开始搓招的帧。"""
from .catalog import SPECS
from .command_history import skill_release_frames
from .high_jump_input import high_jump_prefix_frames
from .movement_history import flight_prefix_frames, walk_prefix_frames
from .native_mechanics import forward_dash_continuation


def needs_release_prefix(action, state=None):
    spec = SPECS[action]
    if spec.motion or spec.kind not in ("attack", "charge", "dash_attack", "followup", "jump"):
        return True
    # 只为同一个攻击键制造松开沿；D 尚按住不妨碍同帧松 D 并按 A。
    if state is None or len(state.keys) < 6:
        return True
    if spec.kind == "dash_attack":
        # 前冲进入最短持续时间后，旧输入回中会先触发 204；先确认前方向再按攻击键。
        # 若前方向已由游戏回执确认，则仍可直接出招，不额外延长稳定前冲的指令。
        column = {1: 2, 4: 3, 8: 4}[spec.button]
        return bool(state.keys[column]) or state.keys[0]*state.facing <= 0
    if spec.button:
        return bool(state.keys[{1: 2, 2: 5, 4: 3, 8: 4}[spec.button]])
    return state.keys[1] < 0


def activation_step(action, state=None):
    spec = SPECS[action]
    if forward_dash_continuation(action, state):
        return 0
    if spec.kind == "flight":
        return flight_prefix_frames(action, state)
    if spec.kind == "hold":
        return walk_prefix_frames(action, state)
    if spec.kind == "high_jump":
        return 1
    if spec.kind == "charge" and not spec.motion:
        return int(needs_release_prefix(action, state))
    if spec.kind in ("skill", "charge"):
        return 1+len(spec.motion)
    if spec.kind == "border_escape":
        return 3
    if spec.motion:
        return len(spec.motion)
    if spec.kind in ("attack", "dash_attack", "followup", "jump"):
        return int(needs_release_prefix(action, state))
    return 0


def activation_latency(action, state=None):
    spec = SPECS[action]
    if spec.kind == "high_jump":
        return high_jump_prefix_frames(action, state)+1
    if spec.kind in ("skill", "charge") and spec.motion:
        return skill_release_frames(action, state)+1+2*len(spec.motion)
    return activation_step(action, state)+1
