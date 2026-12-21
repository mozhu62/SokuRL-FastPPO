from __future__ import annotations

from soku_iql.bc_core.action_space import ACTION_COUNT, NEUTRAL_ACTION_ID, decode


def is_graze_candidate(action_id: int) -> bool:
    direction, buttons = decode(action_id)
    return bool(buttons & 2 and direction != 5)


def action_group(action_id: int) -> str:
    direction, buttons = decode(action_id)
    if buttons & 1:
        return "体术"
    if buttons & 4:
        return "轻弹幕"
    if buttons & 8:
        return "重弹幕"
    if is_graze_candidate(action_id):
        return "DASH/擦弹移动"
    if direction != 5:
        return "普通移动"
    return "无动作"


def grouped_action_counts(action_ids, counts):
    result = {}
    for action_id, count in zip(action_ids, counts):
        group = action_group(action_id)
        result[group] = result.get(group, 0) + int(count)
    return result


def role_probabilities(action_ids, probabilities):
    return {"standing_guard": 0.0, "crouching_guard": 0.0,
            "graze": sum(float(probabilities[i]) for i, action in enumerate(action_ids)
                         if is_graze_candidate(action))}


def validate_required_actions(action_ids):
    if list(action_ids) != list(range(ACTION_COUNT)) or NEUTRAL_ACTION_ID not in action_ids:
        raise ValueError("动作输出必须是完整且有序的 IQL Joint144")
