"""用过去输入恢复飞翔意图；未来动作只用于确认停止标签。"""
import numpy as np
from soku_ppo.action_level.actions import AgentAction as A


def continuous(shard, start, end):
    return (0 <= start <= end < len(shard["episode_id"])
            and shard["episode_id"][start] == shard["episode_id"][end]
            and shard["transition_valid"][start:end].all()
            and not shard["terminated"][start:end].any())


def flight_contexts(shard):
    n = len(shard["episode_id"])
    cats, values, buttons = (shard[k] for k in ("state_categorical", "state_continuous", "action_buttons"))
    result = []
    heading, started = 5, 0
    for t in range(n):
        # state[t] 只看 input[t-1]；input[t] 是待预测目标，不能进入 TCN。
        if (t == 0 or not continuous(shard, t-1, t) or cats[t, 0] != 214
                or cats[t, 1] in (5, 6) or not buttons[t-1, 1]):
            heading = 5
            result.append(("", 5, 0, 0))
            continue
        direction = int(5 + shard["action_horizontal"][t-1] - 3 * shard["action_vertical"][t-1])
        if direction != 5 and direction != heading:
            heading, started = direction, t-1
        if heading == 5:
            result.append(("", 5, 0, 0))
            continue
        h = (heading - 1) % 3 - 1
        v = 1 - (heading - 1) // 3
        relative = int(5 + h * values[t, 4] - 3 * v)
        result.append((f"FLY_{relative}", heading, 2, started))
    return result


def flight_control_events(shard, contexts, skipped):
    """D 释放是控制事件，不要求未来先进入 9；GameAction 重启由原生事件提取器确认。"""
    cats, values, buttons = (shard[k] for k in ("state_categorical", "state_continuous", "action_buttons"))
    events = []
    for q in np.flatnonzero(cats[:, 0] == 214):
        q = int(q)
        if q < 1 or not continuous(shard, q-1, q+1):
            continue
        if min(values[q, 16:18]) <= 0 or np.any(buttons[max(0, q-12):q+1, 4:]):
            continue
        if np.any(buttons[q, (0, 2, 3)]):
            skipped["flight_release_or_turn_combined_with_attack"] += 1
            continue
        held, previous = bool(buttons[q, 1]), bool(buttons[q-1, 1])
        direction = int(5 + shard["action_horizontal"][q] * values[q, 4] - 3 * shard["action_vertical"][q])
        edge, kind = False, None
        if previous and not held:
            if values[q, 5] <= 0:
                skipped["flight_release_after_spirit_exhausted"] += 1
                continue
            action = A.STOP_FLY if direction == 5 else A(f"STOP_FLY_{direction}")
            kind, edge = "D_RELEASE", True
        elif held and previous and contexts[q][0] and cats[q, 1] not in (5, 6):
            if cats[q+1, 0] != 214 or cats[q+1, 1] in (5, 6):
                continue
            absolute = int(5 + shard["action_horizontal"][q] - 3 * shard["action_vertical"][q])
            if absolute != 5 and absolute != contexts[q][1]:
                if values[q, 4] != values[q+1, 4]:
                    skipped["flight_turn_facing_changed_during_input"] += 1
                    continue
                action, kind, edge = A(f"FLY_{direction}"), "D_HELD_DIRECTION_CHANGE", True
            elif (q-contexts[q][3]) % 4 == 0:
                action, kind = A.KEEP_FLY, "D_HELD"
        if kind is not None:
            status = 'OBSERVATION_ONLY_FLIGHT_EXHAUSTED' if values[q, 5] <= 0 else 'LABELED_CONTINUOUS_CONTROL'
            events.append(dict(status=status, event_kind="FLIGHT_CONTROL_EDGE" if edge else "FLIGHT_CONTROL_HOLD",
                request_row=q, transition_row=q+1, source=214, source_block=int(cats[q, 1]),
                source_frame=int(values[q, 6]), target=int(cats[q+1, 0]), agent_action=action.value,
                control_kind=kind, control_keyframe=edge, human_relative_direction=direction,
                verification_basis="INPUT_RELEASE_ACK" if kind == "D_RELEASE" else "INPUT_DIRECTION_ACK",
                runtime_execution_certified=False))
    return events


def flight_labels(shard, contexts, skipped):
    # 旧离线入口仍可复用语义标签；新版关键帧入口额外保留事件与关键帧权重。
    return [(e["request_row"], A(e["agent_action"])) for e in flight_control_events(shard, contexts, skipped)
            if e['status'] == 'LABELED_CONTINUOUS_CONTROL']
