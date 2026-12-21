"""按可观察的空地、装备和 A 链前提对齐请求时间；不查询 Graph 或修改动作标签。"""
from soku_ppo.action_level.catalog import SPECS, expected_actions
from soku_ppo.action_level.input_phase import input_phase, preparation_phase
from .keyframe_phase import state_at


def align_source_prerequisite(raw, transition, action, request):
    if request < 0:
        return request
    target = int(raw["state_categorical"][transition, 0])
    spec = SPECS[action]

    def compatible(state):
        if spec.kind == "jump" and state.action_lock > 1:
            return False
        if spec.kind == "dash" and spec.direction == 6 and state.action_lock >= 10:
            return False
        if spec.kind == "border_escape" and not 150 <= state.action <= 158:
            return False
        if spec.kind == "dash_attack" and state.action != 200:
            return False
        if spec.kind == "followup" and state.action not in (565, 566):
            return False
        if spec.domain == "ground" and state.airborne or spec.domain == "air" and not state.airborne:
            return False
        if target in (320, 321, 322) and state.action != {320: 300, 321: 320, 322: 321}[target]:
            return False
        return target in expected_actions(action, state)

    # 必须属于最后一个连续兼容区间；之前一次防御或地面技能输入不能跨过后续不兼容状态。
    aligned = request
    for q in range(request, transition):
        state = state_at(raw, q, transition)
        phase = input_phase(state) if q == transition-1 else preparation_phase(action, state)
        if not (compatible(state) or phase and compatible(phase.state)):
            aligned = q+1
    return min(aligned, transition-1)
